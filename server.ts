import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';
import {
  type AssistantActionPayload,
  type FarmSnapshotPayload,
  type GroundingSource,
  executeAssistantTool,
} from './src/utils/assistantActions';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MODEL = 'gemini-4-hydrogen';

function getAiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function formatAiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err ?? 'Unknown error');
  const lower = raw.toLowerCase();
  if (lower.includes('api_key_invalid') || lower.includes('permission_denied') || lower.includes('403')) {
    return {
      status: 403,
      message: 'Please check your Gemini API key in Settings > Secrets and try again.',
    };
  }
  if (lower.includes('resource_exhausted') || lower.includes('429') || lower.includes('quota')) {
    return {
      status: 429,
      message: 'AI usage limit reached right now. Please wait a moment and try again.',
    };
  }
  return {
    status: 500,
    message: raw || 'Unable to complete the AI request. Please try again.',
  };
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '10mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true });
  });

  app.get('/api/live-weather', async (req: Request, res: Response) => {
    const place = typeof req.query.place === 'string' ? req.query.place.trim() : '';
    const rawLat = typeof req.query.lat === 'string' ? Number(req.query.lat) : NaN;
    const rawLon = typeof req.query.lon === 'string' ? Number(req.query.lon) : NaN;

    let latitude = rawLat;
    let longitude = rawLon;
    let locationLabel = '';

    try {
      if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
        if (!place) {
          res.status(400).json({ error: 'Enter a village, town, or city name to fetch live weather.' });
          return;
        }
        const geoUrl = new URL('https://geocoding-api.open-meteo.com/v1/search');
        geoUrl.searchParams.set('name', place);
        geoUrl.searchParams.set('count', '1');
        geoUrl.searchParams.set('language', 'en');
        geoUrl.searchParams.set('format', 'json');

        const geoRes = await fetch(geoUrl.toString());
        if (!geoRes.ok) {
          res.status(502).json({ error: 'Could not look up that location right now.' });
          return;
        }
        const geoData = (await geoRes.json()) as {
          results?: Array<{
            name: string;
            admin1?: string;
            country?: string;
            latitude: number;
            longitude: number;
          }>;
        };
        const hit = geoData.results?.[0];
        if (!hit) {
          res.status(404).json({ error: `Location "${place}" was not found. Try a nearby town or district.` });
          return;
        }
        latitude = hit.latitude;
        longitude = hit.longitude;
        locationLabel = [hit.name, hit.admin1, hit.country].filter(Boolean).join(', ');
      } else {
        locationLabel = `${latitude.toFixed(2)}, ${longitude.toFixed(2)}`;
      }

      const wxUrl = new URL('https://api.open-meteo.com/v1/forecast');
      wxUrl.searchParams.set('latitude', String(latitude));
      wxUrl.searchParams.set('longitude', String(longitude));
      wxUrl.searchParams.set(
        'current',
        'temperature_2m,relative_humidity_2m,wind_speed_10m,wind_gusts_10m,pressure_msl,weather_code'
      );
      wxUrl.searchParams.set('hourly', 'pressure_msl');
      wxUrl.searchParams.set(
        'daily',
        'weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max,wind_gusts_10m_max'
      );
      wxUrl.searchParams.set('timezone', 'auto');
      wxUrl.searchParams.set('forecast_days', '7');

      const wxRes = await fetch(wxUrl.toString());
      if (!wxRes.ok) {
        res.status(502).json({ error: 'Live forecast service is temporarily unavailable.' });
        return;
      }
      const wxData = (await wxRes.json()) as {
        timezone?: string;
        current?: {
          time?: string;
          temperature_2m?: number;
          relative_humidity_2m?: number;
          wind_speed_10m?: number;
          wind_gusts_10m?: number;
          pressure_msl?: number;
          weather_code?: number;
        };
        hourly?: {
          pressure_msl?: number[];
        };
        daily?: {
          time?: string[];
          weather_code?: number[];
          temperature_2m_max?: number[];
          temperature_2m_min?: number[];
          precipitation_probability_max?: number[];
          precipitation_sum?: number[];
          wind_speed_10m_max?: number[];
          wind_gusts_10m_max?: number[];
        };
      };

      const times = wxData.daily?.time ?? [];
      const daily = times.map((date, idx) => ({
        date,
        weatherCode: wxData.daily?.weather_code?.[idx] ?? 0,
        tempMax: Math.round(wxData.daily?.temperature_2m_max?.[idx] ?? 0),
        tempMin: Math.round(wxData.daily?.temperature_2m_min?.[idx] ?? 0),
        rainChance: Math.round(wxData.daily?.precipitation_probability_max?.[idx] ?? 0),
        rainMm: Number((wxData.daily?.precipitation_sum?.[idx] ?? 0).toFixed(1)),
        windMax: Math.round(wxData.daily?.wind_speed_10m_max?.[idx] ?? 0),
        gustMax: Math.round(wxData.daily?.wind_gusts_10m_max?.[idx] ?? 0),
      }));

      const hourlyPressure = wxData.hourly?.pressure_msl ?? [];
      const currentPressure = Number((wxData.current?.pressure_msl ?? hourlyPressure[0] ?? 1013).toFixed(1));
      const pressure24hAhead = hourlyPressure.length > 24 ? hourlyPressure[24] : currentPressure;
      // Positive = falling pressure over the next 24h
      const pressureDrop24h = Number((currentPressure - pressure24hAhead).toFixed(1));

      res.json({
        locationLabel,
        latitude,
        longitude,
        timezone: wxData.timezone ?? 'auto',
        fetchedAt: wxData.current?.time ?? new Date().toISOString(),
        current: {
          temperature: Math.round(wxData.current?.temperature_2m ?? 0),
          humidity: Math.round(wxData.current?.relative_humidity_2m ?? 0),
          windSpeed: Math.round(wxData.current?.wind_speed_10m ?? 0),
          windGust: Math.round(wxData.current?.wind_gusts_10m ?? daily[0]?.gustMax ?? 0),
          pressureMsl: currentPressure,
          pressureDrop24h,
          weatherCode: wxData.current?.weather_code ?? 0,
          rainChance: daily[0]?.rainChance ?? 0,
          rainMm: daily[0]?.rainMm ?? 0,
        },
        daily,
      });
    } catch {
      res.status(502).json({ error: 'Unable to reach live weather service right now.' });
    }
  });

  app.post('/api/crop-doctor', async (req: Request, res: Response) => {
    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error: 'AI service is not configured yet. Set GEMINI_API_KEY in Settings > Secrets.',
      });
      return;
    }

    const { crop, stage, symptomLabel, notes, imageBase64, imageMimeType } = req.body ?? {};
    if (!crop || !stage || !symptomLabel) {
      res.status(400).json({ error: 'Crop, growth stage, and visible symptoms are required.' });
      return;
    }

    const allowedMimes = ['image/jpeg', 'image/png', 'image/webp'];
    const hasValidImage =
      typeof imageBase64 === 'string' &&
      imageBase64.length > 0 &&
      typeof imageMimeType === 'string' &&
      allowedMimes.includes(imageMimeType);

    if (imageBase64 && !hasValidImage) {
      res.status(400).json({ error: 'Uploaded image must be JPEG, PNG, or WebP.' });
      return;
    }

    const promptText = [
      `Crop: ${String(crop)}`,
      `Growth stage: ${String(stage)}`,
      `Primary visible symptom selected by farmer: ${String(symptomLabel)}`,
      notes ? `Farmer notes: ${String(notes)}` : '',
      hasValidImage
        ? 'A photo of the crop is attached. Describe concrete visible observations from the photo (color patterns, lesions, pest signs, leaf curling, or image quality limitations) in imageObservations.'
        : 'No photo was attached. Leave imageObservations as an empty string.',
    ]
      .filter(Boolean)
      .join('\n');

    const input: Array<
      | { type: 'image'; mime_type: string; data: string }
      | { type: 'text'; text: string }
    > = [];

    if (hasValidImage) {
      input.push({
        type: 'image',
        mime_type: imageMimeType,
        data: imageBase64,
      });
    }
    input.push({ type: 'text', text: promptText });

    try {
      const interaction = await ai.interactions.create({
        model: MODEL,
        input,
        store: false,
        system_instruction:
          'You are an experienced agricultural extension advisor helping farmers in India. Provide clear, practical, safe, Integrated Pest Management (IPM) oriented crop guidance. Avoid naming unapproved chemical dosages; encourage confirming severe symptoms with a local agriculture extension officer. Keep each field concise and easy for a farmer to read aloud.',
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              summary: {
                type: 'string',
                description: 'Plain-language 1-2 sentence overview of the likely issue.',
              },
              imageObservations: {
                type: 'string',
                description: 'What is visibly seen in the attached photo, or empty string if no photo.',
              },
              likelyCauses: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    cause: { type: 'string' },
                    likelihood: { type: 'string', enum: ['High', 'Medium', 'Low'] },
                    explanation: { type: 'string' },
                  },
                  required: ['cause', 'likelihood', 'explanation'],
                },
              },
              immediateActions: {
                type: 'array',
                items: { type: 'string' },
              },
              prevention: {
                type: 'array',
                items: { type: 'string' },
              },
              seekExpertWhen: {
                type: 'string',
                description: 'Clear signs indicating when to consult a local agriculture officer.',
              },
            },
            required: [
              'summary',
              'imageObservations',
              'likelyCauses',
              'immediateActions',
              'prevention',
              'seekExpertWhen',
            ],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Received an empty response from the AI advisor.' });
        return;
      }

      const report = JSON.parse(rawJson);
      res.json({ report });
    } catch (err) {
      const formatted = formatAiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/detect-disease', async (req: Request, res: Response) => {
    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error: 'AI service is not configured yet. Set GEMINI_API_KEY in Settings > Secrets.',
      });
      return;
    }

    const { crop, imageBase64, imageMimeType } = req.body ?? {};
    const allowedMimes = ['image/jpeg', 'image/png', 'image/webp'];
    if (
      typeof imageBase64 !== 'string' ||
      imageBase64.length === 0 ||
      typeof imageMimeType !== 'string' ||
      !allowedMimes.includes(imageMimeType)
    ) {
      res.status(400).json({ error: 'A valid JPG, PNG, or WebP leaf image is required.' });
      return;
    }

    try {
      const interaction = await ai.interactions.create({
        model: MODEL,
        input: [
          {
            type: 'image',
            mime_type: imageMimeType,
            data: imageBase64,
          },
          {
            type: 'text',
            text: `Inspect this ${crop ? String(crop) : 'crop'} leaf photo for visible disease symptoms, spots, chlorosis, lesions, or pests. Return normalized bounding boxes in [ymin, xmin, ymax, xmax] format scaled 0 to 1000 only where a symptom is visibly present; if the leaf looks healthy, return an empty detections array and explain clearly in summary.`,
          },
        ],
        store: false,
        system_instruction:
          'You are an agricultural computer-vision disease inspection assistant. Describe strictly what is visually visible in the image. Never fabricate lesions on healthy leaves. Keep explanations concise and remind the farmer to confirm serious infections with a local agriculture officer.',
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              summary: { type: 'string' },
              overallHealth: {
                type: 'string',
                enum: ['Healthy appearance', 'Mild stress signs', 'Visible disease signs', 'Unclear image'],
              },
              recommendedAction: { type: 'string' },
              detections: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    label: { type: 'string' },
                    severity: { type: 'string', enum: ['Low', 'Moderate', 'High'] },
                    confidenceLabel: { type: 'string', enum: ['Low', 'Medium', 'High'] },
                    box_2d: {
                      type: 'array',
                      items: { type: 'number' },
                      description: 'Normalized [ymin, xmin, ymax, xmax] from 0 to 1000.',
                    },
                    notes: { type: 'string' },
                  },
                  required: ['label', 'severity', 'confidenceLabel', 'box_2d', 'notes'],
                },
              },
            },
            required: ['summary', 'overallHealth', 'recommendedAction', 'detections'],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Received an empty disease detection result.' });
        return;
      }
      res.json({ result: JSON.parse(rawJson) });
    } catch (err) {
      const formatted = formatAiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/analyze-soil', async (req: Request, res: Response) => {
    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error: 'AI service is not configured yet. Set GEMINI_API_KEY in Settings > Secrets.',
      });
      return;
    }

    const { imageBase64, imageMimeType, notes } = req.body ?? {};
    const allowedMimes = ['image/jpeg', 'image/png', 'image/webp'];
    if (
      typeof imageBase64 !== 'string' ||
      imageBase64.length === 0 ||
      typeof imageMimeType !== 'string' ||
      !allowedMimes.includes(imageMimeType)
    ) {
      res.status(400).json({ error: 'A valid JPG, PNG, or WebP soil or rock image is required.' });
      return;
    }

    const promptText = [
      'Inspect this soil, clod, field surface, or rock photo strictly based on visible colour, grain/texture, cracking, moisture sheen, surface crusting, and stone/gravel fragments.',
      notes ? `Farmer note: ${String(notes)}` : '',
      'Suggest the most likely Indian agricultural soil category, visible rock/mineral signs, suitable crops, and practical soil management steps. State clearly if lighting or photo distance limits certainty, and remind the farmer to confirm pH/NPK/EC with a lab soil health card.',
    ]
      .filter(Boolean)
      .join('\n');

    try {
      const interaction = await ai.interactions.create({
        model: MODEL,
        input: [
          {
            type: 'image',
            mime_type: imageMimeType,
            data: imageBase64,
          },
          {
            type: 'text',
            text: promptText,
          },
        ],
        store: false,
        system_instruction:
          'You are an agricultural soil scientist helping farmers in India inspect soil and rocky field photos. Describe only visible surface clues. Never claim exact pH, NPK, or EC numbers from a photograph alone; always recommend a lab soil test before bulk amendments.',
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              likelySoilType: { type: 'string' },
              visibleRockOrTexture: { type: 'string' },
              drainageImpression: { type: 'string' },
              summary: { type: 'string' },
              suitableCrops: {
                type: 'array',
                items: { type: 'string' },
              },
              improvements: {
                type: 'array',
                items: { type: 'string' },
              },
              labTestReminder: { type: 'string' },
            },
            required: [
              'likelySoilType',
              'visibleRockOrTexture',
              'drainageImpression',
              'summary',
              'suitableCrops',
              'improvements',
              'labTestReminder',
            ],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Received an empty soil analysis response.' });
        return;
      }
      res.json({ analysis: JSON.parse(rawJson) });
    } catch (err) {
      const formatted = formatAiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/weather-advice', async (req: Request, res: Response) => {
    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error: 'AI service is not configured yet. Set GEMINI_API_KEY in Settings > Secrets.',
      });
      return;
    }

    const { temperature, rainChance, windSpeed, humidity, crop, stage, location } = req.body ?? {};
    if (
      typeof temperature !== 'number' ||
      typeof rainChance !== 'number' ||
      typeof windSpeed !== 'number'
    ) {
      res.status(400).json({ error: 'Valid temperature, rain chance, and wind speed are required.' });
      return;
    }

    const prompt = [
      `Location / field note: ${location ? String(location) : 'General farm'}`,
      `Crop & stage: ${crop ? String(crop) : 'Mixed crops'}${stage ? ` (${String(stage)})` : ''}`,
      `Temperature: ${temperature}°C`,
      `Rain chance: ${rainChance}%`,
      `Wind speed: ${windSpeed} km/h`,
      typeof humidity === 'number' ? `Humidity: ${humidity}%` : '',
      'Give concise, practical field action advice for today.',
    ]
      .filter(Boolean)
      .join('\n');

    try {
      const interaction = await ai.interactions.create({
        model: MODEL,
        input: prompt,
        store: false,
        system_instruction:
          'You are a practical farm weather advisor. Base your advice strictly on the weather numbers supplied by the farmer—never claim you fetched live forecasts. Keep recommendations concrete, concise, and focused on irrigation, spraying timing, heat/disease monitoring, and safe field work.',
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              headline: { type: 'string' },
              irrigationTip: { type: 'string' },
              sprayingWindow: { type: 'string' },
              cropCareNote: { type: 'string' },
              checklist: {
                type: 'array',
                items: { type: 'string' },
              },
            },
            required: ['headline', 'irrigationTip', 'sprayingWindow', 'cropCareNote', 'checklist'],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Received an empty weather advisory.' });
        return;
      }
      res.json({ advice: JSON.parse(rawJson) });
    } catch (err) {
      const formatted = formatAiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/predict-outlook', async (req: Request, res: Response) => {
    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error: 'AI service is not configured yet. Set GEMINI_API_KEY in Settings > Secrets.',
      });
      return;
    }

    const { crop, priceSummary, harvestSummary, livestockSummary, weatherSummary } = req.body ?? {};
    const context = [
      crop ? `Primary crop focus: ${String(crop)}` : '',
      priceSummary ? `Mandi price trend data: ${String(priceSummary)}` : '',
      harvestSummary ? `Harvest revenue scenario: ${String(harvestSummary)}` : '',
      livestockSummary ? `Livestock projection: ${String(livestockSummary)}` : '',
      weatherSummary ? `Latest weather & risk screening: ${String(weatherSummary)}` : '',
    ]
      .filter(Boolean)
      .join('\n');

    if (!context) {
      res.status(400).json({ error: 'Provide at least one farm summary section to analyze.' });
      return;
    }

    try {
      const interaction = await ai.interactions.create({
        model: MODEL,
        input: `Review these farmer-entered projections and return practical next steps, key uncertainties, and what extra records would improve future estimates:\n\n${context}`,
        store: false,
        system_instruction:
          'You are a careful agricultural planning advisor helping farmers in India interpret simple trend and budget projections. Never claim statistical certainty or live market/weather access. Highlight assumptions plainly and suggest concrete 7-day actions.',
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              headline: { type: 'string' },
              keyRisks: {
                type: 'array',
                items: { type: 'string' },
              },
              nextWeekActions: {
                type: 'array',
                items: { type: 'string' },
              },
              dataToLogNext: {
                type: 'array',
                items: { type: 'string' },
              },
            },
            required: ['headline', 'keyRisks', 'nextWeekActions', 'dataToLogNext'],
          },
        },
      });

      const rawJson = interaction.output_text?.trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Received an empty outlook response.' });
        return;
      }
      res.json({ outlook: JSON.parse(rawJson) });
    } catch (err) {
      const formatted = formatAiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  app.post('/api/assistant', async (req: Request, res: Response) => {
    const ai = getAiClient();
    if (!ai) {
      res.status(503).json({
        error: 'AI service is not configured yet. Set GEMINI_API_KEY in Settings > Secrets.',
      });
      return;
    }

    const { question, history, language, farmSnapshot } = req.body ?? {};
    const trimmedQ = typeof question === 'string' ? question.trim() : '';
    if (!trimmedQ) {
      res.status(400).json({ error: 'Please enter or speak a farming question.' });
      return;
    }

    const snapshot: FarmSnapshotPayload =
      farmSnapshot && typeof farmSnapshot === 'object'
        ? (farmSnapshot as FarmSnapshotPayload)
        : {
            priceCount: 0,
            uniqueCrops: [],
            averagePrice: 0,
            highestPrice: null,
            lowestPrice: null,
            recentPrices: [],
            totalDailyMilkLitres: 0,
            totalDailyEggs: 0,
            livestockLogCount: 0,
            latestWeather: null,
            recentCropChecks: [],
          };

    const systemInstruction = `You are Naresh Smart Agri AI, an actionable voice-first agricultural advisor for farmers (especially smallholder farmers in South India). Reply in ${
      language === 'te'
        ? 'simple natural Telugu'
        : language === 'hi'
          ? 'simple natural Hindi'
          : 'simple, clear English'
    }.

You have real app tools connected directly to the farmer's workspace:
- Use calculate_irrigation when the farmer asks about irrigation water volume, litres, cubic meters, or pump runtime.
- Use add_crop_price when the farmer asks to save, log, or record a crop mandi price.
- Use log_livestock_record when the farmer asks to log dairy cows, buffaloes, chickens, milk, eggs, or daily feed cost.
- Use save_weather_note when the farmer asks to save local temperature, rain chance, or wind readings.
- Use get_farm_snapshot when the farmer asks about their saved crop prices, milk/egg totals, recent weather logs, or crop checks.
- Use google_search for current MSP rates, government schemes (PM-KISAN, crop insurance), recent market trends, or live agricultural information.

Keep spoken answers concise (2–5 short sentences or clean bullet points) with no markdown clutter, so text-to-speech reads smoothly. Never claim you saved or calculated something unless you actually called the tool. Remind farmers to confirm serious disease outbreaks or restricted treatments with a local agriculture or veterinary officer.`;

    const tools = [
      { type: 'google_search' as const },
      {
        type: 'function' as const,
        name: 'calculate_irrigation',
        description:
          'Calculate irrigation water volume (litres and m3), optional pump runtime, and drip savings vs flood irrigation.',
        parameters: {
          type: 'object',
          properties: {
            areaAcres: { type: 'number', description: 'Field area in acres (must be > 0).' },
            depthMm: { type: 'number', description: 'Target water depth in millimetres (>= 0).' },
            efficiencyPct: {
              type: 'number',
              description: 'System efficiency % (50 flood, 75 sprinkler, 90 drip). Default 80.',
            },
            flowRateLpm: {
              type: 'number',
              description: 'Optional pump flow rate in litres per minute.',
            },
          },
          required: ['areaAcres', 'depthMm'],
        },
      },
      {
        type: 'function' as const,
        name: 'add_crop_price',
        description: "Save a new mandi/market crop price record into the farmer's Crop Price Tracker.",
        parameters: {
          type: 'object',
          properties: {
            crop: { type: 'string', description: 'Crop name, e.g. Paddy, Chilli, Turmeric.' },
            place: { type: 'string', description: 'Market or village name, e.g. Eluru market.' },
            price: { type: 'number', description: 'Price in INR per quintal (> 0).' },
            notes: { type: 'string', description: 'Optional quality or variety note.' },
          },
          required: ['crop', 'place', 'price'],
        },
      },
      {
        type: 'function' as const,
        name: 'log_livestock_record',
        description: "Log a dairy cattle, buffalo, or poultry record into the farmer's Dairy & Poultry tracker.",
        parameters: {
          type: 'object',
          properties: {
            animal: {
              type: 'string',
              description: 'Type of farm livestock: Dairy cows, Buffaloes, or Chickens.',
            },
            count: { type: 'number', description: 'Number of animals or birds (>= 1).' },
            milkPerAnimal: {
              type: 'number',
              description: 'Litres of milk per animal per day (for cows/buffaloes).',
            },
            pricePerLitre: {
              type: 'number',
              description: 'Milk selling rate in INR per litre.',
            },
            eggsPerDay: {
              type: 'number',
              description: 'Total eggs collected per day (for chickens).',
            },
            pricePerEgg: {
              type: 'number',
              description: 'Selling rate in INR per egg.',
            },
            feedCostPerDay: {
              type: 'number',
              description: 'Total daily feed cost in INR.',
            },
            notes: { type: 'string', description: 'Optional health or feed notes.' },
          },
          required: ['animal', 'count'],
        },
      },
      {
        type: 'function' as const,
        name: 'save_weather_note',
        description: "Save a local weather observation and field advisory into the farmer's Weather Notes log.",
        parameters: {
          type: 'object',
          properties: {
            temperature: { type: 'number', description: 'Local temperature in Celsius.' },
            rainChance: { type: 'number', description: 'Rain chance percentage (0 to 100).' },
            windSpeed: { type: 'number', description: 'Wind speed in km/h.' },
            humidity: { type: 'number', description: 'Optional relative humidity %.' },
            location: { type: 'string', description: 'Field or village label.' },
          },
          required: ['temperature', 'rainChance', 'windSpeed'],
        },
      },
      {
        type: 'function' as const,
        name: 'get_farm_snapshot',
        description:
          "Read the farmer's currently saved crop prices, daily milk/egg output, latest weather note, and recent crop doctor checks.",
        parameters: {
          type: 'object',
          properties: {
            reason: { type: 'string', description: 'Short note on what summary is needed.' },
          },
        },
      },
    ];

    const turns = Array.isArray(history)
      ? history
          .slice(-8)
          .filter(
            (m): m is { role: 'user' | 'assistant'; text: string } =>
              Boolean(m) &&
              (m.role === 'user' || m.role === 'assistant') &&
              typeof m.text === 'string' &&
              m.text.trim().length > 0
          )
      : [];

    const conversationText =
      turns.length > 0
        ? [
            'Previous conversation context:',
            ...turns.map((t) => `${t.role === 'user' ? 'Farmer' : 'Advisor'}: ${t.text}`),
            '',
            `New farmer question: ${trimmedQ}`,
          ].join('\n')
        : trimmedQ;

    const collectSources = (steps: unknown[]): GroundingSource[] => {
      const byUrl = new Map<string, GroundingSource>();
      for (const rawStep of steps) {
        const step = rawStep as {
          type?: string;
          content?: Array<{
            type?: string;
            annotations?: Array<{ type?: string; url?: string; title?: string }>;
          }>;
        };
        if (step.type === 'model_output') {
          for (const block of step.content ?? []) {
            if (block.type === 'text') {
              for (const ann of block.annotations ?? []) {
                if (ann.type === 'url_citation' && ann.url && !byUrl.has(ann.url)) {
                  byUrl.set(ann.url, { url: ann.url, title: ann.title });
                }
              }
            }
          }
        }
      }
      return Array.from(byUrl.values()).slice(0, 5);
    };

    try {
      const interaction1 = await ai.interactions.create({
        model: MODEL,
        input: conversationText,
        store: false,
        system_instruction: systemInstruction,
        tools,
      });

      const stepList1 = interaction1.steps ?? [];
      const pendingCalls = stepList1.filter(
        (step): step is Extract<typeof step, { type: 'function_call' }> =>
          step.type === 'function_call'
      );

      const executedActions: AssistantActionPayload[] = [];
      let finalAnswer = interaction1.output_text?.trim() ?? '';
      let sources = collectSources(stepList1);

      if (pendingCalls.length > 0) {
        const resultSteps = pendingCalls.map((call) => {
          const args =
            call.arguments && typeof call.arguments === 'object'
              ? (call.arguments as Record<string, unknown>)
              : {};
          const outcome = executeAssistantTool(call.name, args, snapshot);
          if (outcome.action) {
            executedActions.push(outcome.action);
          }
          return {
            type: 'function_result' as const,
            call_id: call.id,
            name: call.name,
            result: JSON.stringify(outcome.result),
          };
        });

        const interaction2 = await ai.interactions.create({
          model: MODEL,
          input: [
            { type: 'user_input' as const, content: [{ type: 'text' as const, text: conversationText }] },
            ...stepList1,
            ...resultSteps,
          ],
          store: false,
          system_instruction: systemInstruction,
          tools,
        });

        finalAnswer = interaction2.output_text?.trim() || finalAnswer;
        const turn2Sources = collectSources(interaction2.steps ?? []);
        const merged = new Map<string, GroundingSource>();
        for (const s of [...sources, ...turn2Sources]) {
          merged.set(s.url, s);
        }
        sources = Array.from(merged.values()).slice(0, 5);
      }

      if (!finalAnswer && executedActions.length === 0) {
        res.status(502).json({ error: 'Received an empty answer from the assistant.' });
        return;
      }

      res.json({
        answer: finalAnswer || 'Done — I completed that action in your farm workspace.',
        actions: executedActions,
        sources,
      });
    } catch (err) {
      const formatted = formatAiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Naresh Smart Agri AI running at http://localhost:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
