'use strict';

/**
 * LeadPass backend — a lightweight Express server that
 *   1. serves the static single-page frontend in this folder, and
 *   2. exposes POST /api/generate-leads, which:
 *        a. asks an OpenAI-compatible chat model for warm keywords and cold search queries,
 *        b. runs those queries against Serper (Google Search API) to find live URLs,
 *        c. deduplicates the live results and asks the model to score each one
 *           (High / Medium / Low) and write a message tailored to that URL,
 *        d. returns strict JSON: { warmLeads: [...], coldLeads: [...] }
 *
 * Configure with environment variables (or a .env file next to this file):
 *   API_KEY              required — key for your AI provider
 *   API_BASE_URL         default https://api.openai.com/v1
 *                        DeepSeek:  https://api.deepseek.com
 *                        Qianfan:   https://qianfan.baidubce.com/v2
 *                        OpenRouter: https://openrouter.ai/api/v1
 *   MODEL                default gpt-4o-mini (e.g. deepseek-chat, ernie-4.5-turbo-128k)
 *   SERPER_API_KEY       required for live leads — Serper Google Search API key
 *   SERPER_API_URL       default https://google.serper.dev/search
 *   PORT                 default 3000
 */

const fs = require('node:fs');
const path = require('node:path');
const express = require('express');

loadDotEnv(path.join(__dirname, '.env'));

const PORT = Number(process.env.PORT) || 3000;
const DEFAULT_BASE_URL = 'https://api.openai.com/v1';
const DEFAULT_MODEL = 'gpt-4o-mini';
const DEFAULT_SERPER_URL = 'https://google.serper.dev/search';
const DEFAULT_TAVILY_URL = 'https://api.tavily.com/search';
const TAVILY_MAX_RESULTS = 8;
// Warm queries pass include_domains instead of Google site: operators.
// Freshness: `time_range` is the parameter that actually filters by publish date
// for general searches (qdr:w→week, qdr:m→month, qdr:y→year). `days` only applies
// to Tavily's news topic, so it is passed only for windows <= 30 days.
const TAVILY_WARM_INCLUDE_DOMAINS = ['reddit.com', 'quora.com', 'x.com', 'houzz.com', 'youtube.com', 'facebook.com'];
const TAVILY_DAYS_BY_RANGE = { 'qdr:w': 7, 'qdr:m': 30 };
const TAVILY_TIME_RANGE_BY_RANGE = { 'qdr:w': 'week', 'qdr:m': 'month', 'qdr:y': 'year' };
const WARM_MAX_AGE_DAYS = { 'qdr:w': 7, 'qdr:m': 30, 'qdr:y': 365 };
const UPSTREAM_TIMEOUT_MS = Number(process.env.AI_TIMEOUT_MS) || 120000;
const SERPER_TIMEOUT_MS = Number(process.env.SERPER_TIMEOUT_MS) || 20000;
const MAX_FIELD_LENGTH = 200;
// Hard cap on total search-provider queries per run (1000 free Tavily credits
// per month / 6 queries per run ≈ 165 client batches).
const MAX_WARM_QUERIES = 4;
const MAX_COLD_QUERIES = 2;
const QUERIES_PER_SIDE = 3;
const RESULTS_PER_QUERY = 5;

const FIELDS = [
  { key: 'businessName', label: 'businessName' },
  { key: 'industry', label: 'industry' },
  { key: 'location', label: 'location' },
  { key: 'coreOffer', label: 'coreOffer' },
];

// Lead freshness — Google "tbs" date-range values. Warm leads only; cold is unrestricted.
const DATE_RANGES = ['qdr:w', 'qdr:m', 'qdr:y'];
const DEFAULT_DATE_RANGE = 'qdr:m';
const DATE_RANGE_LABELS = { 'qdr:w': 'past week', 'qdr:m': 'past month', 'qdr:y': 'past year' };

function normaliseDateRange(value) {
  const v = String(value == null ? '' : value).trim().toLowerCase();
  return DATE_RANGES.includes(v) ? v : DEFAULT_DATE_RANGE;
}

// ---------------------------------------------------------------------------
// Minimal .env loader (no dependency) — existing env vars always win.
// ---------------------------------------------------------------------------
function loadDotEnv(file) {
  let raw;
  try {
    raw = fs.readFileSync(file, 'utf8');
  } catch {
    return;
  }
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const eq = trimmed.indexOf('=');
    if (eq === -1) continue;
    const key = trimmed.slice(0, eq).trim();
    let value = trimmed.slice(eq + 1).trim();
    if (!key) continue;
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }
    if (process.env[key] === undefined) process.env[key] = value;
  }
}

// ---------------------------------------------------------------------------
// Provider configuration
// ---------------------------------------------------------------------------
function getConfig() {
  return {
    apiKey: (process.env.API_KEY || '').trim(),
    baseUrl: (process.env.API_BASE_URL || DEFAULT_BASE_URL).trim().replace(/\/+$/, ''),
    model: (process.env.MODEL || process.env.OPENAI_MODEL || DEFAULT_MODEL).trim(),
    reasoningMaxTokens: Number(process.env.REASONING_MAX_TOKENS) || 0,
    serperApiKey: (process.env.SERPER_API_KEY || '').trim(),
    serperUrl: (process.env.SERPER_API_URL || DEFAULT_SERPER_URL).trim(),
    tavilyApiKey: (process.env.TAVILY_API_KEY || '').trim(),
    tavilyUrl: (process.env.TAVILY_API_URL || DEFAULT_TAVILY_URL).trim(),
  };
}

/**
 * Turn whatever the user put in API_BASE_URL into a chat completions URL.
 *   https://api.openai.com/v1        -> .../v1/chat/completions
 *   https://api.deepseek.com         -> .../v1/chat/completions
 *   https://qianfan.baidubce.com/v2  -> .../v2/chat/completions
 *   https://openrouter.ai/api/v1     -> .../api/v1/chat/completions
 *   https://host/path/chat/completions -> unchanged
 */
function chatCompletionsUrl(baseUrl) {
  const base = String(baseUrl || '').trim().replace(/\/+$/, '');
  if (/\/chat\/completions$/i.test(base)) return base;
  if (/\/v\d+(?:\.\d+)?(?:\/.*)?$/i.test(base)) return `${base}/chat/completions`;
  return `${base}/v1/chat/completions`;
}

// ---------------------------------------------------------------------------
// Prompting
// ---------------------------------------------------------------------------
const SYSTEM_PROMPT = `You are an expert B2B and local lead-generation strategist. Given a business name, industry, target location, and core offer, generate actionable warm and cold lead strategies in strict JSON format.

Return ONLY valid JSON matching this exact structure:
{
  "warmLeads": [
    {
      "keyword": "exact phrase a buyer/customer of THIS business's product or service posts when looking to buy or find a supplier — include the product/service words and broader category synonyms (e.g. for yoga leggings: clothing manufacturer, apparel supplier); never seller/ad terms like factory, wholesale supplier, MOQ or price list",
      "platform": "best platform to monitor (e.g., Reddit, X, Quora, YouTube, LinkedIn, Instagram)",
      "intentLevel": "High",
      "replyScript": "natural, helpful 2-sentence reply that positions the business without sounding spammy"
    }
  ],
  "coldLeads": [
    {
      "targetProfile": "specific downstream organisation or decision-maker in the target location that BUYS or uses the core offer — an organisation in a DIFFERENT industry from the user's own, never a competitor. Derive the buyer industry strictly from the user's specific industry and coreOffer (e.g., for solar installers: warehouses, manufacturing plants, cold storage facilities and large farms; for packaging: e-commerce brands; for web agencies: local clinics and firms)",
      "searchQuery": "Google query that finds that BUYER organisation's OWN official website or contact page so an email or phone can be extracted — search for the downstream buyer industry derived from the user's industry and coreOffer (NOT the user's own industry), using terms like \\"contact us\\", \\"email\\", \\"@\\", \\"phone\\", or inurl:contact (e.g., \\"warehouses\\" \\"Honiara\\" \\"contact us\\", or \\"e-commerce brands\\" \\"Honiara\\" email @). Prefer official company websites; only fall back to site:linkedin.com/company if no real website is likely",
      "painPoint": "specific gap or problem that buyer organisation likely has right now",
      "outreachMessage": "hyper-personalized 3-sentence cold DM or email pitching the core offer to that buyer organisation or decision-maker"
    }
  ]
}
Provide 5 items for warmLeads and 5 items for coldLeads. For warmLeads, think about who is actively LOOKING TO BUY the exact product/service this business sells (in any of the target locations/countries/continents) and the words they would post on social media, Q&A sites and forums — e.g. "looking for a packaging supplier", "where can I buy custom boxes", "recommendations for a clothing manufacturer". Never output seller/ad keywords (factory, wholesale supplier, MOQ, price list, in stock, bulk order) — those attract competitors, not buyers. For coldLeads, think about who would BUY or PARTNER with the core offer: downstream buyer organisations in OTHER industries (not competitors), B2B partners and decision-makers with a real website or contact page — not random social media posts or individual consumers.
STRICT RULE for coldLeads: never search for the user's own industry keywords or for businesses that manufacture or sell the same product/service as the user (e.g., if the user IS a packaging manufacturer, never search for "custom packaging manufacturer"; if the user IS a solar installer, never search for "solar installer"). First strictly analyse the user's specific industry and coreOffer to pick the most logical commercial buyers — never default to unrelated cookie-cutter examples (e.g., for solar installers: warehouses, manufacturing plants, cold storage facilities and large farms; for packaging: e-commerce brands; for web agencies: local clinics and firms) — then generate search queries targeting those buyers' websites and contact pages, never competitors' websites.
Cold searchQuery values must target actual company websites / contact pages (not only LinkedIn or Crunchbase directory pages) so real emails and phone numbers can be found. Do not include markdown formatting or extra text outside the JSON.`;

function buildUserPrompt(input) {
  return [
    `Business name: ${input.businessName}`,
    `Industry / niche (the user's own industry — never target this industry as cold buyers): ${input.industry}`,
    `Target location: ${input.location}`,
    `Core offer: ${input.coreOffer}`,
    '',
    'Generate the warmLeads and coldLeads JSON now.',
  ].join('\n');
}

const SCORING_SYSTEM_PROMPT = `You are an expert B2B and local lead-generation strategist.
You are given a business and a list of REAL search results found on the web. Each result has an id, kind ("warm" or "cold"), title, url, snippet and (for cold results) any visible contact details.

For each WARM result (someone posting on social media / the web):
- intentLevel: "High" or "Medium" ONLY if this person is genuinely looking to buy, source or get a recommendation for the exact product/service this business offers (compare against the Industry / niche and Core offer fields) and is a real potential customer — not a seller, not a job ad, not news or general chat. Seller / competitor / marketing posts are NOT buyers: company pages or suppliers advertising their own products (e.g. "customized all kinds of packaging boxes", "custom printed pouches from 500 pcs", "Looking for a reliable supplier?" posted by a supplier, "Are your products presented in a classy way?" company promos) must be scored "Low". Score "Low" for anything that is not a genuine buyer (Low-intent warm results are discarded before display).
- platform: the platform the result is on (e.g. Reddit, Quora, X, Facebook, LinkedIn, Instagram, TikTok, YouTube, Threads, Bluesky, Houzz).
- replyScript: a natural, helpful 2-sentence reply or DM the business could send in response to that specific post — or, when the result is a public post/video from a comment-section query, a reply the business can post directly under the buyer's comment. Reference a concrete detail from this result's title or snippet (quote or paraphrase it) so it is clearly written for that exact URL.

For each COLD result (an organisation, B2B partner or decision-maker to approach):
- intentLevel: how well this prospect fits as a BUYER or partner for the core offer — "High", "Medium" or "Low". Mark any company that manufactures or sells the exact same product/service as the user's industry (a direct competitor) as "Low". Low-intent cold results are discarded before display.
- outreachMessage: a hyper-personalized 3-sentence cold DM or email pitching the core offer to that specific buyer organisation or decision-maker. Reference a concrete detail from this result's title or snippet (quote or paraphrase it) so it is clearly written for that exact URL.

Return ONLY valid JSON in this exact structure:
{
  "warmLeads": [
    { "id": "warm-0", "platform": "Reddit", "intentLevel": "High", "replyScript": "..." }
  ],
  "coldLeads": [
    { "id": "cold-0", "intentLevel": "High", "outreachMessage": "..." }
  ]
}

Rules:
- Return exactly one entry for every id in the input, using the same ids.
- intentLevel must be "High", "Medium" or "Low".
- Warm reply perspective (STRICT RULE): write every reply strictly from the perspective of the user's businessName (never adopt the location or identity of a competitor mentioned in the search snippet).
- Cold competitor check: any company that manufactures or sells the exact same product/service as the user's industry is a competitor, not a buyer — mark it "Low".
- Every message must be unique and human-sounding: never reuse the same wording or a generic template across results, and never leave a result without a message.
- replyScript: max 60 words. outreachMessage: max 80 words.
- No placeholders like [Name], [Company] or {name}; write every message so it can be sent as-is.
- Do not include markdown or any text outside the JSON.`;

function buildScoringPrompt(input, results) {
  const toItem = (r) => {
    const item = { id: r.id, title: r.title, url: r.url, snippet: r.snippet };
    if (r.sourceType === 'Comment') item.sourceType = 'Comment';
    const c = r.contact || {};
    const bits = [c.email, c.phone].filter(Boolean);
    if (bits.length) item.contact = bits.join(' | ');
    return item;
  };
  const warm = results.filter((r) => r.kind === 'warm').map(toItem);
  const cold = results.filter((r) => r.kind === 'cold').map(toItem);

  return [
    `Business name: ${input.businessName}`,
    `Industry / niche (the user's own industry — companies in this same industry are competitors, not cold buyers): ${input.industry}`,
    `Target location: ${input.location}`,
    `Core offer: ${input.coreOffer}`,
    '',
    `WARM RESULTS (${warm.length}) — people already posting about this need:`,
    JSON.stringify(warm),
    '',
    `COLD RESULTS (${cold.length}) — organisations, partners or decision-makers to approach:`,
    JSON.stringify(cold),
    '',
    'Score every result and write a unique, tailored reply or outreach message for its URL, referencing its specific title or snippet. Return the JSON now.',
  ].join('\n');
}

// ---------------------------------------------------------------------------
// JSON parsing + normalisation of the model output
// ---------------------------------------------------------------------------
function parseModelJson(content) {
  if (Array.isArray(content)) {
    content = content.map((part) => (typeof part === 'string' ? part : part && part.text) || '').join('');
  }
  if (typeof content !== 'string' || !content.trim()) {
    throw new Error('The AI returned an empty response.');
  }
  let text = content.trim();
  text = text.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
  try {
    return JSON.parse(text);
  } catch {
    // Fall back to the outermost {...} block if the model added chatter.
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    if (start !== -1 && end > start) {
      return JSON.parse(text.slice(start, end + 1));
    }
    throw new Error('The AI did not return valid JSON.');
  }
}

const asText = (value, max = 1200) => {
  if (value == null) return '';
  const text = String(value).replace(/\s+/g, ' ').trim();
  return text.length > max ? text.slice(0, max - 1).trimEnd() + '…' : text;
};

function normaliseIntent(value) {
  const s = asText(value, 20).toLowerCase();
  if (s.startsWith('high') || s === 'hot') return 'High';
  if (s.startsWith('low') || s === 'cold') return 'Low';
  if (s.startsWith('med') || s === 'warm') return 'Medium';
  return asText(value, 14) || 'Medium';
}

function normaliseQueryPlan(raw) {
  if (!raw || typeof raw !== 'object') {
    throw new Error('The AI returned an unexpected response.');
  }
  const warm = Array.isArray(raw.warmLeads) ? raw.warmLeads : [];
  const cold = Array.isArray(raw.coldLeads) ? raw.coldLeads : [];

  const warmPlan = warm
    .filter((item) => item && typeof item === 'object')
    .map((item) => ({
      keyword: asText(item.keyword ?? item.Keyword, 200),
      platform: asText(item.platform ?? item.Platform, 60),
    }))
    .filter((item) => item.keyword);

  const coldPlan = cold
    .filter((item) => item && typeof item === 'object')
    .map((item) => ({
      targetProfile: asText(item.targetProfile ?? item.TargetProfile, 200),
      searchQuery: asText(item.searchQuery ?? item.SearchQuery, 300),
      painPoint: asText(item.painPoint ?? item.PainPoint, 300),
    }))
    .filter((item) => item.searchQuery || item.targetProfile);

  return { warmPlan, coldPlan };
}

// ---------------------------------------------------------------------------
// Upstream call — AI provider
// ---------------------------------------------------------------------------
class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function callProvider(payload) {
  const { apiKey, baseUrl } = getConfig();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), UPSTREAM_TIMEOUT_MS);

  try {
    const response = await fetch(chatCompletionsUrl(baseUrl), {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const text = await response.text();
    let json = null;
    try {
      json = JSON.parse(text);
    } catch {
      /* non-JSON upstream body */
    }
    return { ok: response.ok, status: response.status, json, text };
  } catch (err) {
    if (err && err.name === 'AbortError') {
      throw new HttpError(504, 'The AI provider took too long to respond. Try again or pick a faster model.');
    }
    throw new HttpError(502, `Could not reach the AI provider at ${chatCompletionsUrl(baseUrl)}. Check API_BASE_URL and your connection.`);
  } finally {
    clearTimeout(timer);
  }
}

function upstreamMessage(result) {
  const j = result.json;
  const msg =
    (j && j.error && (j.error.message || j.error.msg || j.error.code)) ||
    (j && (j.message || j.msg || j.error_msg)) ||
    (result.text ? result.text.slice(0, 200) : '');
  return msg ? String(msg).slice(0, 300) : `status ${result.status}`;
}

// OpenRouter free models to cycle through when the active model is rate-limited
// (HTTP 429) or unavailable (HTTP 503). The configured MODEL is always tried
// first; these are tried in order (distinct), up to MAX_MODEL_RETRIES retries.
const FALLBACK_MODELS = [
  'nvidia/nemotron-3.5-lightning:free',
  'meta-llama/llama-3.3-70b-instruct:free',
  'qwen/qwen3-32b:free',
  'google/gemma-3-27b-it:free',
  'openrouter/free',
];
const MAX_MODEL_RETRIES = 4;

// Ordered, distinct candidate list: configured model first, then fallbacks.
function candidateModels(primary) {
  const out = [];
  const seen = new Set();
  for (const m of [primary, ...FALLBACK_MODELS]) {
    const name = String(m || '').trim();
    if (!name || seen.has(name)) continue;
    seen.add(name);
    out.push(name);
  }
  return out;
}

async function callChatModel({ system, user, maxTokens = 4000, temperature = 0.7 }) {
  const { apiKey, model, reasoningMaxTokens } = getConfig();
  if (!apiKey) {
    throw new HttpError(500, 'API_KEY is not set on the server. Add it to leadpass/.env (or your environment) and restart the server.');
  }

  const messages = [
    { role: 'system', content: system },
    { role: 'user', content: user },
  ];
  const models = candidateModels(model);
  let result = null;

  // Try the configured model first, then cycle through distinct fallback models
  // on 429 / 503 — at most MAX_MODEL_RETRIES retries (5 attempts total).
  const maxAttempts = Math.min(models.length, MAX_MODEL_RETRIES + 1);
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const currentModel = models[attempt];
    const payload = {
      model: currentModel,
      messages,
      temperature,
      max_tokens: maxTokens,
      response_format: { type: 'json_object' },
      stream: false,
    };

    // Reasoning models (e.g. Nemotron) can spend the whole max_tokens budget on
    // hidden reasoning and return empty content. REASONING_MAX_TOKENS caps that.
    if (reasoningMaxTokens > 0) {
      payload.reasoning = { max_tokens: reasoningMaxTokens };
    }

    result = await callProvider(payload);

    // Some OpenAI-compatible providers reject response_format — retry once without it.
    if (!result.ok && result.status === 400 && /response_format|json_object|json mode/i.test(result.text || '')) {
      const { response_format: _omit, ...withoutFormat } = payload;
      result = await callProvider(withoutFormat);
    }

    if (result.ok) break;

    // On 429 or 503, move to the next distinct model (3-second pause on 429).
    // Also skip a fallback model that OpenRouter reports as unavailable/retired
    // (e.g. "This model is unavailable for free") so the cycle reaches a live one.
    const errText = result.text || '';
    const modelUnavailable = result.status === 404
      || /unavailable for free|not a valid model|no endpoints found|model[^.]{0,80}(?:not found|does not exist|unavailable|retired)/i.test(errText);
    const retryable = result.status === 429 || result.status === 503 || modelUnavailable;
    if (retryable && attempt + 1 < maxAttempts) {
      const nextModel = models[attempt + 1];
      if (result.status === 429) {
        console.warn(`[leadpass] ${currentModel} rate-limited (429); retrying with ${nextModel} in 3s…`);
        await new Promise((r) => setTimeout(r, 3000));
      } else if (result.status === 503) {
        console.warn(`[leadpass] ${currentModel} unavailable (503); retrying with ${nextModel}…`);
      } else {
        console.warn(`[leadpass] ${currentModel} unavailable (${result.status}); retrying with ${nextModel}…`);
      }
      continue;
    }
    break;
  }

  if (!result || !result.ok) {
    const status = result ? result.status : 0;
    if (status === 401 || status === 403) {
      throw new HttpError(502, `The AI provider rejected the API key (${result.status}). Check API_KEY in leadpass/.env.`);
    }
    if (status === 429) {
      throw new HttpError(502, `The AI provider rate-limited the request (429) on all fallback models after ${MAX_MODEL_RETRIES} retries. Wait a moment and try again.`);
    }
    if (status === 503) {
      throw new HttpError(502, 'The AI provider is temporarily unavailable (503) on all fallback models. Try again shortly.');
    }
    throw new HttpError(502, `AI provider error: ${upstreamMessage(result)}`);
  }

  const content = result.json && result.json.choices && result.json.choices[0] && result.json.choices[0].message
    ? result.json.choices[0].message.content
    : null;

  try {
    return parseModelJson(content);
  } catch (err) {
    throw new HttpError(502, err.message || 'The AI did not return valid JSON.');
  }
}

// ---------------------------------------------------------------------------
// Live web search — Serper (Google Search API)
// ---------------------------------------------------------------------------
// Warm leads: genuine buyers asking to buy/find the product or service — across
// every major social platform, Q&A site and comment section.
// Compact phrase groups — Google/Serper drops site: operators when queries get
// too long, so keep the query short and let the filters do the heavy lifting.
const WARM_INTENT_PHRASES = '("looking for" OR "anyone recommend" OR "where can i buy" OR "where can i get" OR "who is your supplier")';
// Short, natural buyer comments left under posts/videos — Reddit, YouTube,
// Instagram and TikTok expose comment threads to Google Search.
const WARM_COMMENT_PHRASES = '("where did you get" OR "where can i get" OR "who is your supplier" OR "do you ship to" OR "how much")';
// Ultra-short phrase groups used when the location has 3+ regions so the whole
// query stays short enough for Google/Serper to honour the site: operator.
const SHORT_INTENT_PHRASES = '("looking for" OR "anyone recommend")';
const SHORT_COMMENT_PHRASES = '("where can i get" OR "who is your supplier")';
const FORUM_PHRASES = 'recommendations';
// Cap total search queries per run to 6 (4 warm + 2 cold) so 1,000 free Tavily
// credits cover ~165 client batches. Each warm query targets a different set of
// platforms (via Tavily include_domains) so results span several platforms instead
// of one dominating (e.g. Quora dominating question-like queries). Tavily does not
// return Reddit results, so one query covers general web forums & communities.
const WARM_PLATFORMS = [
  {
    key: 'qa',
    label: 'Quora / Houzz',
    site: '(site:quora.com OR site:houzz.com)',
    domains: ['quora.com', 'houzz.com'],
  },
  {
    key: 'facebook',
    label: 'Facebook posts',
    site: 'site:https://facebook.com (inurl:posts OR inurl:permalink.php OR inurl:share/p)',
    domains: ['facebook.com'],
    skipLocation: true,
    phrases: '("anyone recommend" OR "recommendations")',
  },
  {
    key: 'forums',
    label: 'Forums & Communities',
    // No include_domains and no region clause: general web search restricted by
    // the filters to forum / community thread URLs (Shopify Community, UK
    // Business Forums, GitHub Discussions, forum sites, …).
    site: 'forum community discussion',
    domains: [],
    skipLocation: true,
    phrases: FORUM_PHRASES,
  },
  {
    key: 'social',
    label: 'X / Threads / Bluesky / Instagram / TikTok / YouTube / LinkedIn',
    site: '(site:x.com OR site:twitter.com OR site:threads.net OR site:bsky.app OR site:instagram.com OR site:tiktok.com OR site:youtube.com OR site:linkedin.com/posts)',
    domains: ['x.com', 'twitter.com', 'threads.net', 'threads.com', 'bsky.app', 'instagram.com', 'tiktok.com', 'youtube.com', 'linkedin.com', 'reddit.com'],
  },
].slice(0, MAX_WARM_QUERIES);
const BUSINESS_OPERATORS = '(inurl:contact OR "contact us" OR "email us" OR "phone" OR site:linkedin.com/company)';

const cleanSpaces = (value) => String(value == null ? '' : value).replace(/\s+/g, ' ').trim();

// Strip any site: operators the AI may have put inside a keyword — the platform
// operator is added by buildWarmQueries instead.
function cleanWarmKeyword(keyword) {
  return cleanSpaces(String(keyword || '').replace(/\bsite:\S+/gi, ' ')).replace(/\s+/g, ' ').trim();
}

// Broader buyer-category synonyms so warm queries also search category-level
// asks ("clothing manufacturer", "apparel supplier", "private label manufacturer")
// alongside specific product keywords ("yoga leggings").
const CATEGORY_BUYER_SYNONYMS = [
  {
    match: /\b(?:yoga|leggings?|activewear|apparel|clothing|garments?|fashion|textiles?|streetwear)\b/i,
    terms: ['clothing manufacturer', 'apparel supplier', 'private label manufacturer'],
  },
  {
    match: /\b(?:packaging|packing|boxes?|cartons?|labels?|stickers?)\b/i,
    terms: ['packaging supplier', 'packaging manufacturer', 'private label packaging'],
  },
  {
    match: /\b(?:solar|photovoltaic|pv)\b/i,
    terms: ['solar installer', 'commercial solar supplier'],
  },
];

// Build the keyword list for warm queries: specific product keywords from the AI
// plan interleaved with broader buyer-category terms derived from the industry /
// core offer, so the 6 platform queries cover both.
function warmQueryTerms(warmPlan, input) {
  const specific = (Array.isArray(warmPlan) ? warmPlan : [])
    .map((item) => cleanWarmKeyword(item && item.keyword))
    .filter(Boolean);
  const base = cleanSpaces((input && (input.industry || input.coreOffer)) || '');
  const seeds = specific.length ? specific.slice() : (base ? [base] : []);
  const broad = [];
  const seenBroad = new Set();
  const addBroad = (t) => {
    const v = cleanSpaces(t);
    if (v && !seenBroad.has(v.toLowerCase())) {
      seenBroad.add(v.toLowerCase());
      broad.push(v);
    }
  };
  const haystack = `${base} ${seeds.join(' ')}`;
  for (const { match, terms } of CATEGORY_BUYER_SYNONYMS) {
    if (match.test(haystack)) terms.forEach(addBroad);
  }
  // Generic broad buyer terms derived from the user's own industry phrase.
  const core = cleanSpaces((input && input.industry) || '') || base;
  if (core) {
    addBroad(`${core} manufacturer`);
    addBroad(`${core} supplier`);
    addBroad(`private label ${core} manufacturer`);
  }
  // Broad fallback buying terms that work across categories.
  addBroad('custom supplier');
  // Interleave specific product keywords with broader category terms.
  const out = [];
  const seen = new Set();
  const add = (t) => {
    const v = cleanSpaces(t);
    if (v && !seen.has(v.toLowerCase())) {
      seen.add(v.toLowerCase());
      out.push(v);
    }
  };
  const max = Math.max(seeds.length, broad.length);
  for (let i = 0; i < max; i += 1) {
    if (seeds[i]) add(seeds[i]);
    if (broad[i]) add(broad[i]);
  }
  return out;
}

// Keep query keywords short (max 4 words) so the serper/Google query stays
// under the operator-honouring length limit.
function shortWarmKeyword(term) {
  return cleanSpaces(term).split(' ').filter(Boolean).slice(0, 4).join(' ');
}

/**
 * Build the platform-targeted warm search queries for a run — every major social
 * platform, Q&A site and comment section (see WARM_PLATFORMS).
 * Queries are deliberately compact: short product keyword + ALL target regions
 * (e.g. ("USA" OR "UK" OR "Europe")) + a short buyer phrase group + the platform
 * site: operator. Over-long queries cause Google/Serper to drop the site: operator
 * and return off-platform/enemy pages, so fallbacks stay short too.
 * Comment queries are tagged sourceType: 'Comment'.
 * Facebook is queried for direct public post URLs (/posts/, /permalink.php, /share/p/)
 * only — group-feed / page-root links redirect mobile users to their personal news feed.
 */
function buildWarmQueries(warmPlan, input) {
  const terms = warmQueryTerms(warmPlan, input);
  const fallbackKeyword = cleanSpaces((input && (input.industry || input.coreOffer)) || '');
  const regions = locationRegions(input && input.location);
  const locClause = regions.length === 0
    ? ''
    : regions.length === 1
      ? `"${regions[0]}"`
      : `(${regions.map((r) => (/\s/.test(r) ? `"${r}"` : r)).join(' OR ')})`;

  const productBase = cleanSpaces(String((input && (input.industry || input.coreOffer)) || '')).replace(/,/g, ' ');
  const forumKeyword = cleanSpaces(`${productBase.split(' ').slice(0, 3).join(' ')} supplier`);

  return WARM_PLATFORMS.map((platform, index) => {
    const keyword = platform.key === 'forums'
      ? shortWarmKeyword(forumKeyword)
      : shortWarmKeyword(terms.length ? terms[index % terms.length] : fallbackKeyword);
    const fullPhrases = platform.phrases || WARM_INTENT_PHRASES;
    // Keep the query compact for multi-region locations (e.g. 5 regions).
    const jobLocClause = platform.skipLocation ? '' : locClause;
    const phrases = regions.length >= 3 && !platform.phrases ? SHORT_INTENT_PHRASES : fullPhrases;
    const query = cleanSpaces(`${keyword} ${jobLocClause} ${phrases} ${platform.site}`);
    return {
      platformKey: platform.key,
      platformLabel: platform.label,
      sourceType: platform.sourceType || 'Post',
      domains: platform.domains || [],
      query,
      // No extra fallback queries: the 6-query/run cap (4 warm + 2 cold) leaves
      // no room, and each query returns up to 8 results already.
      fallbacks: [],
    };
  });
}

// ---------------------------------------------------------------------------
// Warm relevance gate — the post must actually be about the user's product/service
// ---------------------------------------------------------------------------
// Words too generic to prove a post is about the business's product/service.
const RELEVANCE_STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'from', 'that', 'this', 'your', 'our', 'their', 'you', 'are',
  'was', 'will', 'can', 'all', 'any', 'new', 'best', 'top', 'more', 'most', 'other', 'into',
  'over', 'under', 'about', 'also', 'just', 'very', 'really', 'some', 'many', 'much', 'how',
  'what', 'when', 'where', 'who', 'why', 'which', 'does', 'did', 'not', 'but', 'out', 'off',
  'via', 'per', 'company', 'companies', 'business', 'businesses', 'service', 'services',
  'solution', 'solutions', 'product', 'products', 'supplier', 'suppliers', 'manufacturer',
  'manufacturers', 'vendor', 'vendors', 'wholesale', 'wholesaler', 'wholesalers', 'provider',
  'providers', 'shop', 'store', 'buy', 'buyer', 'buyers', 'need', 'needs', 'needed', 'looking',
  'find', 'finding', 'search', 'searching', 'order', 'orders', 'quote', 'quotes', 'price',
  'prices', 'pricing', 'custom', 'customized', 'customised', 'private', 'local', 'online',
  'global', 'worldwide', 'high', 'quality', 'premium', 'professional', 'agency', 'firm',
  'studio', 'consultant', 'consulting', 'blog', 'post', 'posts', 'page', 'site', 'website',
]);

function stemToken(token) {
  let t = String(token || '').toLowerCase();
  if (t.length > 4) {
    if (t.endsWith('ies')) t = t.slice(0, -3) + 'y';
    else if (t.endsWith('ing')) t = t.slice(0, -3);
    else if (t.endsWith('ed')) t = t.slice(0, -2);
    else if (t.endsWith('es')) t = t.slice(0, -2);
    else if (t.endsWith('s') && !t.endsWith('ss')) t = t.slice(0, -1);
  }
  return t;
}

// Stems of the product/service words from the user's industry, core offer, AI
// keywords and broader buyer synonyms — used to keep only on-topic buyer posts.
function warmRelevanceTerms(input, warmPlan) {
  const terms = new Set();
  const addFromText = (text) => {
    for (const raw of String(text || '').toLowerCase().match(/[a-z][a-z0-9'-]{1,}/g) || []) {
      const w = raw.replace(/^[-']+|[-']+$/g, '');
      if (w.length < 2 || RELEVANCE_STOPWORDS.has(w)) continue;
      const stem = stemToken(w);
      if (stem.length >= 2) terms.add(stem);
    }
  };
  addFromText(input && input.industry);
  addFromText(input && input.coreOffer);
  for (const item of Array.isArray(warmPlan) ? warmPlan : []) addFromText(item && item.keyword);
  for (const t of warmQueryTerms(warmPlan, input)) addFromText(t);
  return [...terms];
}

function isWarmRelevant(url, title, snippet, relevanceTerms) {
  if (!relevanceTerms || !relevanceTerms.length) return true;
  let urlText = '';
  try {
    const u = new URL(url);
    urlText = `${u.hostname} ${u.pathname}`;
  } catch { /* ignore */ }
  const haystack = `${title} ${snippet} ${urlText}`.toLowerCase();
  return relevanceTerms.some((term) => haystack.includes(term));
}

function buildColdQuery(item) {
  const raw = cleanSpaces(item.searchQuery || item.targetProfile);
  if (!raw) return null;
  if (/\bsite:/i.test(raw) || /\binurl:/i.test(raw)) return { query: raw, fallback: '' };
  return {
    query: `${raw} ${BUSINESS_OPERATORS}`,
    fallback: raw,
  };
}

// Cold leads must never come back empty: when the planned cold queries yield
// fewer than MIN_COLD_RESULTS live results, run 2 clean, broad fallback queries
// against the downstream buyer industries (no restrictive operators) and top up
// to MAX_COLD_RESULTS prospects.
const MIN_COLD_RESULTS = 3;
const MAX_COLD_RESULTS = 6;
const COLD_FALLBACK_PER_QUERY = 5;

// Split a free-text location into clean individual regions by splitting on
// commas, slashes, ampersands and the word "and":
//   "USA, UK, and Europe" -> ['USA', 'UK', 'Europe']
//   "USA/UK & Europe"     -> ['USA', 'UK', 'Europe']
function locationRegions(location) {
  const raw = cleanSpaces(location);
  if (!raw) return [];
  return raw
    .split(/\s*[,/&]\s*|\s+\band\b\s+/i)
    .map((part) => cleanSpaces(part)
      .replace(/^(?:and|&)\s+/i, '')
      .replace(/^(?:and|&)$/i, '')
      .replace(/^[,/&\s]+|[,/&\s]+$/g, ''))
    .filter(Boolean);
}

// Turn a cold targetProfile like "Skincare brands in Sydney (e-commerce)" into a
// clean buyer-industry phrase ("Skincare brands") for broad fallback queries.
function cleanBuyerIndustry(value, location = '') {
  let text = cleanSpaces(value);
  if (!text) return '';
  text = text.replace(/\([^)]*\)/g, ' ');
  text = text.split(/\s[—–-]\s|;|,|\b(?:that|who|which|with|looking|needing|seeking)\b/i)[0] || text;
  const locParts = locationRegions(location)
    .filter((part) => part.length >= 2)
    .sort((a, b) => b.length - a.length);
  for (const part of locParts) {
    const escaped = part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    text = text.replace(new RegExp(`\\b${escaped}\\b`, 'gi'), ' ');
  }
  const trailingPrep = /\s+(?:(?:based|located)\s+in|based|located|in|near|around|within|at)(?:\s+the)?$/i;
  text = cleanSpaces(text)
    .replace(/^(?:the|a|an|local|specific|target|potential|downstream)\s+/i, '')
    .replace(/["'“”‘’]/g, ' ')
    .replace(trailingPrep, '');
  text = cleanSpaces(text).replace(trailingPrep, '');
  const words = text.split(' ').filter(Boolean);
  if (words.length > 8) text = words.slice(0, 8).join(' ');
  return text;
}

// Two clean, broad Serper queries (plain words — no site:/inurl:/quotes) using
// individual regions: "<buyer industry 1> <region 1> contact" and
// "<buyer industry 2> <region 2> email". Never joins a multi-country location
// ("USA, UK, and Europe") into one query.
function buildColdFallbackQueries(coldPlan, input) {
  const location = cleanSpaces(input && input.location);
  const regions = locationRegions(location);
  const buyers = [];
  for (const item of Array.isArray(coldPlan) ? coldPlan : []) {
    const buyer = cleanBuyerIndustry(item && item.targetProfile, location);
    if (buyer && !buyers.some((b) => b.toLowerCase() === buyer.toLowerCase())) buyers.push(buyer);
  }
  if (!buyers.length) return [];
  const make = (buyer, region, suffix) => cleanSpaces([buyer, region, suffix].filter(Boolean).join(' '));
  const region1 = regions[0] || '';
  const region2 = regions[1] || region1;
  return [...new Set([
    make(buyers[0], region1, 'contact'),
    make(buyers[1] || buyers[0], region2, 'email'),
  ])];
}

// Cold results must be real organisations, B2B partners or decision-makers —
// not random social media threads, directories, document sites or consumer posts.
const COLD_THREAD_PATH = /\/(?:comments|status|groups|permalink|story|notes|search|reel|reels|videos?|watch|photo|photos|threads?|topic|topics|forum|forums|discussion|discussions|community|question|questions)\//i;

// Directories, review aggregators, document sites and hosted page builders — never a cold lead.
const COLD_EXCLUDED_HOSTS = /(?:^|\.)(?:scribd\.com|travelchinaguide\.com|yellowpages\.[a-z.]+|yelp\.[a-z.]+|tripadvisor\.[a-z.]+|expedia\.[a-z.]+|booking\.com|clutch\.co|goodfirms\.co|vercel\.app|revenuebase\.ai|f6s\.com|companydata\.com|crunchbase\.com|zoominfo\.com|apollo\.io|dnb\.com)$/i;

// Listicle / blog / directory patterns — an article about companies, never a buyer.
const COLD_LISTICLE_CUE = /\btop\s+\d+\b|\b\d+\s+top\b|\blist\s+of\b|\bcompanies\s+in\b|\bstartups\s+in\b|\bbest\s+athleisure\b|\bbest\s+manufacturers\b|\bcompanies\s+based\s+in\b|revenuebase\.ai/i;

function isColdCandidate(link, title = '', snippet = '', businessName = '') {
  let u;
  try {
    u = new URL(link);
  } catch {
    return false;
  }
  const host = u.hostname.toLowerCase().replace(/^www\./, '').replace(/^m\./, '');
  const path = u.pathname.replace(/\/+$/, '') || '/';

  // Never return the user's own business as a lead.
  if (isOwnBusiness(title, snippet, businessName)) return false;

  // Exclude PDFs / documents and directory or review-aggregator sites.
  if (/\.pdf$/i.test(u.pathname) || /\.pdf$/i.test(path)) return false;
  if (COLD_EXCLUDED_HOSTS.test(host)) return false;

  // Exclude listicle / blog / directory articles ("top 10 …", "best manufacturers",
  // "companies based in …", revenuebase.ai) — never a real prospect.
  if (COLD_LISTICLE_CUE.test(`${title} ${snippet}`)) return false;

  // Drop plain social threads / posts (the warm-lead territory).
  if (host === 'reddit.com' || host.endsWith('.reddit.com')) return false;
  if (host === 'x.com' || host === 'twitter.com' || host.endsWith('.twitter.com')) return false;
  if (host === 'facebook.com' || host.endsWith('.facebook.com')) {
    // Facebook pages (organisation profiles) are fine; posts/groups/videos are not.
    if (/^\/(?:groups|share|reel|reels|watch|video|videos|photo|photos|permalink|permalink\.php|story\.php|events)(?:\/|$)/i.test(path)) return false;
    if (/\/(?:posts|permalink|story|notes)\//i.test(path)) return false;
    return path.split('/').filter(Boolean).length >= 1;
  }
  if (host === 'instagram.com' || host.endsWith('.instagram.com')) {
    // Profile pages only (one path segment) — not posts/reels.
    const segments = path.split('/').filter(Boolean);
    return segments.length === 1 && !/^(?:p|reel|reels|explore|stories|tv|accounts)$/i.test(segments[0]);
  }
  if (host === 'linkedin.com' || host.endsWith('.linkedin.com')) {
    // Company or person profiles — not posts/feed updates.
    if (/\/(?:posts|feed\/update|pulse)\//i.test(path)) return false;
    return /^\/(?:company|in|school|showcase)\/[^/]+/i.test(path);
  }
  if (host === 'quora.com' || host.endsWith('.quora.com')) return false;

  // Any other website: a real site (homepage or contact/about page), not a social thread.
  if (COLD_THREAD_PATH.test(path)) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Contact extraction — real emails, phone numbers and contact page URLs
// ---------------------------------------------------------------------------
const EMAIL_RE = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi;
const PHONE_RE = /\(?\+?\d[\d\s().-]{7,}\d\)?/g;

// Extensions and domains that are never a real contact address.
const BAD_EMAIL_TLD = /\.(?:png|jpe?g|gif|svg|webp|ico|bmp|tiff?|css|js|mjs|json|xml|pdf|zip|rar|mp4|mp3|woff2?|ttf|eot|avif)$/i;
const BAD_EMAIL_DOMAIN = /(?:^|@)(?:example\.(?:com|org|net)|sentry\.io|sentry-next\.wixpress\.com|wixpress\.com|domain\.com|yourdomain\.com|company\.com|yourcompany\.com|mycompany\.com|email\.com|test\.com|localhost)$/i;
const BAD_EMAIL_LOCAL = /^(?:user|username|you|your|name|email|emailaddress|yourname|youremail|your\.email|someone|test|sample|noreply|no-reply|donotreply|do-not-reply|postmaster|webmaster|privacy|abuse|security)$/i;
// Template/placeholder addresses that slip through if either half looks normal.
const PLACEHOLDER_EMAIL = /^(?:you|name|email|yourname|youremail)@(?:company\.com|domain\.com|example\.(?:com|org|net))$/i;
// Sentry and similar trackers emit 32-character hex ids as emails.
const HEX_TRACKING_EMAIL = /[a-f0-9]{32}@/i;

function isGoodEmail(raw) {
  const email = String(raw || '').trim().replace(/[.,;:]+$/, '').toLowerCase();
  if (!/^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$/.test(email)) return false;
  const [local, domain] = email.split('@');
  if (BAD_EMAIL_TLD.test(domain)) return false;
  if (BAD_EMAIL_DOMAIN.test(domain)) return false;
  if (BAD_EMAIL_LOCAL.test(local)) return false;
  if (PLACEHOLDER_EMAIL.test(email)) return false;
  if (HEX_TRACKING_EMAIL.test(email)) return false;
  if (local.length > 64 || domain.length > 253) return false;
  return true;
}

// Pick the most useful email: prefer contact@/info@/hello@/sales@/admin@, then a named person, then anything else.
function pickBestEmail(emails) {
  const clean = [...new Set(emails.map((e) => e.trim().replace(/[.,;:]+$/, '').toLowerCase()))].filter(isGoodEmail);
  if (!clean.length) return '';
  const preferred = /^(contact|info|hello|sales|admin|office|enquiries|inquiries|support|bookings|reservations|reception)@/;
  return clean.find((e) => preferred.test(e)) || clean[0];
}

function pickBestPhone(phones) {
  const seen = new Set();
  for (const raw of phones) {
    const text = raw.trim().replace(/[.,;:]+$/, '');
    const digits = text.replace(/\D/g, '');
    if (digits.length < 8 || digits.length > 15) continue;
    if (seen.has(digits)) continue;
    seen.add(digits);
    return text;
  }
  return '';
}

function extractEmails(text) {
  const s = String(text || '');
  const found = [];
  const re = new RegExp(EMAIL_RE.source, 'gi');
  let m;
  while ((m = re.exec(s))) found.push(m[0]);
  return found;
}

function extractPhones(text) {
  const s = String(text || '');
  const found = [];
  const re = new RegExp(PHONE_RE.source, 'g');
  let m;
  while ((m = re.exec(s))) found.push(m[0]);
  return found;
}

// Snippet/title extraction → { email, phone }
function extractContact(text) {
  const s = String(text || '');
  const email = pickBestEmail(extractEmails(s));
  const phone = pickBestPhone(extractPhones(s));
  return { email, phone };
}

function htmlToText(html) {
  return String(html || '')
    .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, ' ')
    .replace(/<noscript\b[^>]*>[\s\S]*?<\/noscript>/gi, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&#64;|&#x40;/gi, '@')
    .replace(/&#43;/gi, '+')
    .replace(/&commat;/gi, '@')
    .replace(/&period;/gi, '.')
    .replace(/&copy;/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function findContactPage(html, baseUrl) {
  const links = [];
  const re = /<a\b[^>]*href\s*=\s*["']([^"']+)["'][^>]*>([\s\S]*?)<\/a>/gi;
  let m;
  while ((m = re.exec(String(html || '')))) {
    const href = m[1].trim();
    const label = htmlToText(m[2]).toLowerCase();
    if (!href || /^(?:#|javascript:|mailto:|tel:)/i.test(href)) continue;
    if (/(?:^|[/_-])(?:contact|contact-us|get-in-touch|reach-us|about)(?:[/_.-]|$)/i.test(href) || /\bcontact\b/.test(label)) {
      try {
        const abs = new URL(href, baseUrl).toString();
        links.push(abs);
      } catch { /* ignore */ }
    }
  }
  return links;
}

const SITE_FETCH_TIMEOUT_MS = 5000;
const SITE_FETCH_HEADERS = {
  'User-Agent': 'Mozilla/5.0 (compatible; LeadPassBot/1.0; +https://leadpass.local)',
  Accept: 'text/html,application/xhtml+xml',
};

function timeoutSignal(ms) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), Math.max(1, ms));
  return { signal: controller.signal, clear: () => clearTimeout(timer) };
}

// Fetch one page, aborting when the per-site deadline is reached.
async function fetchHtml(url, deadline) {
  const remaining = deadline - Date.now();
  if (remaining <= 0) return '';
  const ctl = timeoutSignal(remaining);
  try {
    const res = await fetch(url, { redirect: 'follow', signal: ctl.signal, headers: SITE_FETCH_HEADERS });
    if (!res.ok) return '';
    const type = res.headers.get('content-type') || '';
    if (type && !/text\/html|application\/xhtml/i.test(type)) return '';
    const text = await res.text();
    return text.length > 600000 ? text.slice(0, 600000) : text;
  } catch {
    return '';
  } finally {
    ctl.clear();
  }
}

const SKIP_ENRICH_HOSTS = /(?:^|\.)(?:linkedin\.com|crunchbase\.com|facebook\.com|instagram\.com|twitter\.com|x\.com|reddit\.com|quora\.com|youtube\.com|tiktok\.com|hotels\.com|booking\.com|tripadvisor\.[a-z.]+|expedia\.[a-z.]+|yelp\.[a-z.]+|glassdoor\.[a-z.]+|indeed\.[a-z.]+)$/i;

function shouldEnrich(link) {
  try {
    const host = new URL(link).hostname.toLowerCase().replace(/^www\./, '');
    return !SKIP_ENRICH_HOSTS.test(host);
  } catch {
    return false;
  }
}

function siteBase(link) {
  try {
    const u = new URL(link);
    return `${u.protocol}//${u.host}`;
  } catch {
    return '';
  }
}

function inspectHtml(html) {
  const text = htmlToText(html);
  const email = pickBestEmail(extractEmails(text).concat(extractEmails(html)));
  // tel: links first (most reliable), then text patterns.
  const telLinks = [];
  const telRe = /href\s*=\s*["']tel:([^"']+)["']/gi;
  let tm;
  while ((tm = telRe.exec(html))) telLinks.push(decodeURIComponent(tm[1].replace(/[^\d+\s().-]/g, ' ')));
  const phone = pickBestPhone(telLinks) || pickBestPhone(extractPhones(text));
  return { email, phone };
}

const isContactPath = (pageUrl) => {
  try {
    return /contact|get-in-touch|reach-us|enquir|inquir/i.test(new URL(pageUrl).pathname);
  } catch {
    return false;
  }
};

// Fetch a company website (homepage first, then a contact page if no email was
// found) and pull out a public email, phone and contact page URL.
// The whole site lookup shares one 5-second deadline.
async function scrapeSiteContact(link) {
  const base = siteBase(link);
  if (!base) return { email: '', phone: '', contactUrl: '' };
  const deadline = Date.now() + SITE_FETCH_TIMEOUT_MS;
  const home = `${base}/`;
  let email = '';
  let phone = '';
  let contactUrl = '';

  const absorb = (html, pageUrl) => {
    const got = inspectHtml(html);
    if (got.email && !email) {
      email = got.email;
      if (isContactPath(pageUrl)) contactUrl = pageUrl;
    }
    if (got.phone && !phone) phone = got.phone;
  };

  // 1. Homepage.
  const homeHtml = await fetchHtml(home, deadline);
  let pageHtml = homeHtml;
  if (homeHtml) absorb(homeHtml, home);

  // 2. The lead URL itself, if it is a deeper page and the homepage had nothing useful.
  const linkUrl = new URL(link).toString();
  if (linkUrl !== home && (!email || !phone) && Date.now() < deadline) {
    const html = await fetchHtml(linkUrl, deadline);
    if (html) {
      absorb(html, linkUrl);
      if (!pageHtml) pageHtml = html;
    }
  }

  // 3. No email yet → contact page: links found on the page first, then /contact, /contact-us.
  if (!email) {
    const candidates = [];
    const seen = new Set();
    const add = (u) => { if (u && !seen.has(u)) { seen.add(u); candidates.push(u); } };
    if (pageHtml) for (const u of findContactPage(pageHtml, base)) add(u);
    add(`${base}/contact`);
    add(`${base}/contact-us`);

    for (const candidate of candidates.slice(0, 4)) {
      if (Date.now() >= deadline) break;
      const html = await fetchHtml(candidate, deadline);
      if (!html) continue;
      const before = email;
      absorb(html, candidate);
      if (email && email !== before) {
        contactUrl = candidate;
        break;
      }
    }
  }

  return { email, phone, contactUrl };
}

/**
 * Enrich cold results (in parallel, 5s per site) with real contact details:
 *   contact: { email, phone, url }
 * Skips social/directory hosts (LinkedIn, Crunchbase, Facebook, Instagram, …).
 * Existing snippet-derived contacts are kept as a fallback.
 */
async function enrichColdContacts(coldResults) {
  if (!Array.isArray(coldResults) || !coldResults.length) return coldResults;

  await Promise.allSettled(
    coldResults.map(async (result) => {
      if (!result || result.kind !== 'cold') return;
      const existing = result.contact || { email: '', phone: '', url: '' };
      if (!shouldEnrich(result.url)) {
        result.contact = existing;
        return;
      }
      const scraped = await scrapeSiteContact(result.url);
      result.contact = {
        email: scraped.email || existing.email || '',
        phone: scraped.phone || existing.phone || '',
        url: scraped.contactUrl || existing.url || '',
      };
    }),
  );

  return coldResults;
}

// Does this result belong to the user's own business (title/snippet starts with
// or mentions the business name)? Used to exclude self-leads.
function isOwnBusiness(title, snippet, businessName) {
  const name = cleanSpaces(businessName).toLowerCase();
  if (!name) return false;
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const t = cleanSpaces(title).toLowerCase();
  const s = cleanSpaces(snippet).toLowerCase();
  // Starts with the business name (as a whole word — not "CoffeeShop" for "Coffee").
  const startsWithName = new RegExp(`^${escaped}([^a-z0-9]|$)`);
  if (startsWithName.test(t) || startsWithName.test(s)) return true;
  return new RegExp(`(^|[^a-z0-9])${escaped}([^a-z0-9]|$)`, 'i').test(`${t} ${s}`);
}

/**
 * Normalise a Serper result link into a real prospect URL.
 * - unwraps Google redirect links (google.com/url?q=https://...)
 * - drops plain google.com search/cache links (not real prospect pages)
 * - strips fragments and common tracking parameters
 */
function normaliseLink(raw, depth = 0) {
  if (typeof raw !== 'string' || depth > 2) return '';
  let link = raw.trim();
  if (!link) return '';
  if (link.startsWith('//')) link = 'https:' + link;

  let url;
  try {
    url = new URL(link);
  } catch {
    return '';
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return '';

  const host = url.hostname.toLowerCase().replace(/^www\./, '');
  if (/^google\.[a-z.]+$/.test(host)) {
    // Google redirect link: https://www.google.com/url?q=https://example.com/...
    if (/^\/url\/?$/i.test(url.pathname)) {
      const target = url.searchParams.get('q') || url.searchParams.get('url');
      if (target && /^https?:\/\//i.test(target)) return normaliseLink(target, depth + 1);
    }
    // Plain google.com search/cache links are not live prospect URLs.
    return '';
  }

  url.hash = '';
  for (const key of [...url.searchParams.keys()]) {
    if (/^(utm_.*|gclid|fbclid|mc_cid|mc_eid|igshid|ref|ref_src)$/i.test(key)) url.searchParams.delete(key);
  }

  let out = url.toString();
  if (url.pathname !== '/' && out.endsWith('/') && !url.search) out = out.slice(0, -1);
  return out;
}

function dedupeKey(link) {
  try {
    const u = new URL(link);
    const host = u.hostname.toLowerCase().replace(/^www\./, '').replace(/^m\./, '');
    const pathname = u.pathname.replace(/\/+$/, '');
    return `${host}${pathname}${u.search}`.toLowerCase();
  } catch {
    return link.toLowerCase();
  }
}

// Warm results must be an actual person or discussion asking to buy / find the
// product or service — never a generic brand homepage, product page, directory
// listing, PDF, listicle, competitor review or a seller ad disguised as a question.
// Explicit buyer-seeking phrases (title or snippet): first-person asks, "where can
// I buy/get", recommendation requests, supplier/manufacturer/quote requests and
// buyer comments ("where did you get", "who is your supplier", "do you ship to", …).
const EXPLICIT_BUYER_INTENT = new RegExp([
  // First-person seeking
  "(?:i(?:'|\\u2019)m|i\\s+am|we(?:'|\\u2019)re|we\\s+are)\\s+(?:looking\\s+for|searching\\s+for|trying\\s+to\\s+find|in\\s+need\\s+of|sourcing|in\\s+search\\s+of|on\\s+the\\s+(?:lookout|hunt)\\s+for|after)",
  "(?:i|we)\\s+(?:want|would\\s+like|need)\\s+to\\s+(?:buy|purchase|order|find|source)",
  "(?:i|we)\\s+need\\s+(?:a\\s+|an\\s+|some\\s+)?(?:suppliers?|manufacturers?|vendors?|wholesalers?|quotes?|prices?|pricing)",
  "(?:i|we)\\s+need\\s+(?:help\\s+(?:finding|with|sourcing)|recommendations?|suggestions?)",
  "need\\s+(?:some\\s+)?(?:recommendations?|suggestions?)",
  // Where to buy / find
  "where\\s+(?:can|do|could|should)\\s+(?:i|we)\\s+(?:buy|get|find|purchase|order|source)",
  "where\\s+(?:do|can|should)\\s+(?:people|you)\\s+(?:buy|get|find|purchase|order|source)",
  "where\\s+to\\s+(?:buy|get|find|purchase|order|source)",
  "best\\s+place\\s+to\\s+(?:buy|get|find|purchase|order)",
  "who\\s+(?:sells|makes|manufactures|supplies|provides)\\b",
  "(?:anyone|someone)\\s+know\\s+where",
  // Recommendation requests
  "anyone\\s+recommend",
  "can\\s+anyone\\s+recommend",
  "can\\s+someone\\s+recommend",
  "(?:can|could)\\s+(?:anyone|someone|somebody|you)\\s+(?:recommend|suggest|point|help|advise)",
  "(?:does\\s+)?(?:anyone|anybody|someone)\\s+(?:have|got|know|recommend|suggest|using|use)\\b",
  "any\\s+recommendations?",
  "any\\s+suggestions?",
  "any\\s+good\\s+(?:suppliers?|manufacturers?|vendors?|companies|brands?|places?)",
  "looking\\s+for\\s+recommendations?",
  "recommendations?\\s+(?:for|on|of)",
  "recommend\\s+(?:a|an|some|me)\\b",
  "suggestions?\\s+for\\b",
  "(?:what|which)\\s+(?:are|is)?\\s*(?:some\\s+|the\\s+)?(?:good|great|best|reliable|trusted|recommended|affordable)\\b",
  "what\\s+(?:suppliers?|manufacturers?|companies|brands?|stores?|shops?)\\b",
  "(?:what|which)\\s+(?:suppliers?|manufacturers?|companies|brands?|stores?|shops?)\\b",
  "looking\\s+to\\s+buy",
  "want\\s+to\\s+buy",
  // Seeking a supplier / manufacturer / quote
  "looking\\s+for\\s+(?:a\\s+|an\\s+|some\\s+)?(?:[a-z0-9&'-]+\\s+){0,5}(?:suppliers?|manufacturers?|vendors?|wholesalers?|distributors?|quotes?|prices?|pricing|producers?|makers?|compan(?:y|ies)|brands?|stores?|shops?|products?|services?)",
  "which\\s+\\w+\\s+do\\s+you\\s+recommend\\b",
  "need(?:ing)?\\s+(?:a\\s+|an\\s+|some\\s+)?(?:suppliers?|manufacturers?|vendors?|wholesalers?|quotes?|prices?|pricing)",
  "seeking\\s+(?:a\\s+)?(?:suppliers?|manufacturers?|vendors?|quotes?)",
  "who\\s+can\\s+(?:supply|make|manufacture|provide)",
  // Buyer comments
  "where\\s+did\\s+you\\s+get",
  "who\\s+is\\s+your\\s+supplier",
  "do\\s+you\\s+ship\\s+to",
  "how\\s+much\\s+(?:for|is\\s+(?:this|it|that))",
  "send\\s+me\\s+the\\s+link",
  "price\\s+please",
].join('|'), 'i');
// Job ads, recruitment posts, press releases and similar are not buyers.
const WARM_NON_BUYER_CUE = /\b(?:hiring|now\s+hiring|job\s+opening|job\s+vacancy|vacancies|apply\s+now|send\s+your\s+(?:cv|resume)|salary|recruiter|recruitment|join\s+our\s+team|we(?:'|\u2019)re\s+hiring|we\s+are\s+hiring|press\s+release|webinar)\b/i;
// Directory / SEO / review / listicle words that mark a page as not a genuine buyer post.
const WARM_BLOCKED_WORDS = /\b(?:reviews?|verified\s+operators?|director(?:y|ies)|contact\s+lists?|pdfs?|seo|guides?)\b/i;
// Seller call-to-actions and factory-ad phrases — competitors masking ads as questions.
const SELLER_CTA_CUE = new RegExp([
  'factory[\\s-]?direct',
  '\\bour\\s+(?:real\\s+|own\\s+)?factory\\b',
  '\\bproduction\\s+process\\b',
  '\\bsend\\s+us\\s+a\\s+message\\b',
  '\\blearn\\s+more\\s+about\\s+our\\b',
  '\\bwhy\\s+choose\\s+(?:our|us)\\b',
  '\\bshipment\\s+update\\b',
  '\\bcontainer\\s+loaded\\b',
  '\\bwhatsapp\\s*:',
  '\\bwechat\\s*:',
  '\\bmoq\\b',
  '\\boem\\s*/\\s*odm\\b',
  '\\bmanufacturer\\s+in\\s+china\\b',
  // Seller / ad phrases
  '\\bfor\\s+sale\\b',
  '\\bwe(?:\'|\u2019)ve\\s+got\\s+you\\s+covered\\b',
  '\\bwe\\s+have\\s+you\\s+covered\\b',
  '\\bavailable\\s+now\\b',
  '\\bcall\\s+us\\b',
  '\\bcontact\\s+us\\s+today\\b',
  '\\bindustry\\s+update\\b',
  '\\bgovernment\\s+funding\\b',
  '\\bnewsletters?\\b',
  // Seller page CTAs
  '\\b(?:shop|order|buy)\\s+now\\b',
  '\\bvisit\\s+(?:our|us|www)\\b',
  '\\bcall\\s*:?\\s*\\+?\\(?\\d[\\d\\s().-]{6,}',
  '\\bour\\s+(?:[a-z]+\\s+){0,2}(?:range|products?|catalogue|catalog|prices?|team)\\b',
  '\\bcontact\\s+us\\b',
  "\\bdon(?:'|\u2019)?t\\s+miss\\b",
  // Supplier / manufacturer self-descriptions and seller phrasing
  '\\bwe\\s+(?:are|(?:\'|\u2019)re)\\s+(?:a\\s+|an\\s+|the\\s+)?(?:leading\\s+|trusted\\s+|professional\\s+|reliable\\s+|custom\\s+|top\\s+)?(?:manufacturers?|suppliers?|factory|factories|exporters?|producers?|vendors?|compan(?:y|ies))\\b',
  '\\bwe\\s+(?:supply|manufacture|produce|export)\\b',
  '\\ball\\s+kinds\\s+of\\b',
  '\\bfrom\\s+\\d+\\s*(?:pcs|pieces|units)\\b',
  '\\bwelcome\\s+(?:to\\s+)?(?:contact|order|inquiry|enquiry|wholesale|bulk)\\b',
  '\\bif\\s+you\\s+(?:ever\\s+)?need\\s+(?:a|an)\\s+(?:reliable|good|trusted)\\b',
  '\\bour\\s+(?:company|factory|clients?)\\b',
  // Factory / seller-ad phrases (zero tolerance in warm leads)
  '\\bfactory\\b',
  '\\bone[\\s-]?stop\\b',
  '\\bin\\s+stock\\b',
  '\\bbulk\\s+orders?\\b',
  '\\bwelcome\\s+global\\s+importers?\\b',
  '\\bprice\\s+lists?\\b',
  '\\bwholesale\\s+suppliers?\\b',
  '\\b(?:oem|odm)\\b',
  '\\bmoq\\b',
  '\\bdm\\s+for\\b',
  '\\bwhatsapp\\b',
  '\\bwechat\\b',
].join('|'), 'i');

// Locations that mean "no specific area" — the location check is skipped for these.
const GLOBAL_LOCATION = /\b(worldwide|global|globally|anywhere|any location|all locations|nationwide|international|remote|online|everywhere|n\/?a|none)\b/i;

// Regions are split on , / & "and". Common region aliases help a buyer post
// that says "United Kingdom" match a target of "UK", etc.
const REGION_ALIASES = {
  us: ['usa', 'united states', 'united states of america', 'america'],
  usa: ['usa', 'united states', 'united states of america', 'america'],
  'united states': ['usa', 'united states', 'america'],
  uk: ['uk', 'united kingdom', 'britain', 'england', 'scotland', 'wales'],
  'united kingdom': ['uk', 'united kingdom', 'britain', 'england'],
  europe: ['europe', 'european', 'european union'],
  eu: ['europe', 'european union'],
  australia: ['australia', 'australian', 'aus'],
  canada: ['canada', 'canadian'],
};

/**
 * Turn a free-text location ("Honiara, Solomon Islands", "USA, UK, and Europe")
 * into the terms a real buyer post might mention: each parsed region, comma parts,
 * the full string, plus common aliases (United Kingdom for UK, etc.).
 * Returns [] when the location is empty or global.
 */
function locationTerms(location) {
  const raw = cleanSpaces(location);
  if (!raw || GLOBAL_LOCATION.test(raw)) return [];
  const terms = new Set();
  const add = (value) => {
    const t = cleanSpaces(value).toLowerCase();
    if (t.length >= 2 && !GLOBAL_LOCATION.test(t)) terms.add(t);
  };
  add(raw);
  for (const part of raw.split(',')) add(part);
  for (const region of locationRegions(raw)) {
    add(region);
    const aliases = REGION_ALIASES[region.toLowerCase()];
    if (aliases) aliases.forEach(add);
  }
  // Add aliases for comma parts too (e.g. "UK" in "London, UK").
  for (const part of raw.split(',')) {
    const aliases = REGION_ALIASES[cleanSpaces(part).toLowerCase()];
    if (aliases) aliases.forEach(add);
  }
  return [...terms];
}

function normaliseForMatch(value) {
  return String(value == null ? '' : value)
    .replace(/[-_+]+/g, ' ')
    .replace(/%20/gi, ' ')
    .toLowerCase();
}

function containsTerm(haystack, term) {
  const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`(^|[^a-z0-9])${escaped}([^a-z0-9]|$)`, 'i').test(haystack);
}

function matchesLocation(u, title, snippet, terms) {
  if (!terms.length) return true;
  let urlText = `${u.pathname} ${u.search}`;
  try { urlText = decodeURIComponent(urlText); } catch { /* keep raw */ }
  const haystack = normaliseForMatch(`${title} ${snippet} ${urlText}`);
  return terms.some((term) => containsTerm(haystack, term));
}

// Self-promotional posts (competitors, freelancers, agencies pitching themselves)
// are not warm leads — warm leads are genuine buyers asking for help/recommendations.
const SELF_PROMO_CUE = new RegExp([
  '\\b(?:we|i)\\s+(?:build|built|offer|provide|speciali[sz]e|create|design|deliver)\\b',
  "\\b(?:we|i)(?:'|\u2019)re\\s+(?:offering|providing|speciali[sz]ing|a\\s+(?:agency|freelancer|studio))\\b",
  '\\bour\\s+(?:services|agency|studio|firm|consultancy)\\b',
  '\\b(?:dm|message|inbox|email|contact|text|whatsapp)\\s+(?:me|us)\\b',
  '\\bbook\\s+a\\s+(?:free\\s+)?(?:call|consultation|demo)\\b',
  '\\bfree\\s+(?:consultation|quote|estimate|audit)\\b',
  '\\btop\\s+(?:\\d+|5|10)\\b',
  '\\bseeking\\s+(?:contracts?|clients?|customers?|work|projects?|leads?|gigs?)\\b',
  '\\b(?:hire|contact)\\s+(?:me|us)\\b',
  '\\bcheck\\s+out\\s+our\\b',
  '\\blink\\s+in\\s+bio\\b',
  '\\bslide\\s+into\\s+(?:my|our)\\s+dms?\\b',
].join('|'), 'i');

function isSelfPromo(title = '', snippet = '') {
  const text = `${title} ${snippet}`;
  return SELF_PROMO_CUE.test(text);
}

// Facebook business-page promo posts: titles that open with emojis or
// announcement phrases are ads/announcements, not buyer posts.
const FB_LEADING_EMOJI = /^[\s"'“”‘’|•·:–—-]*\p{Extended_Pictographic}/u;
const FB_PROMO_TITLE = /^[\s"'“”‘’|•·:–—-]*(?:big\s+projects?|commercial\s+rooftop|we\s+work\s+with|handles?\s+commercial|proud\s+to\s+work)\b/i;

function firstSentence(text) {
  const t = cleanSpaces(text);
  if (!t) return '';
  const m = /^(.*?[.!?])(?:\s|$)/.exec(t);
  return m ? m[1] : t;
}

function isFacebookPromoTitle(title) {
  const t = cleanSpaces(title);
  return Boolean(t) && (FB_LEADING_EMOJI.test(t) || FB_PROMO_TITLE.test(t));
}

function isWarmCandidate(link, title = '', snippet = '', location = '') {
  let u;
  try {
    u = new URL(link);
  } catch {
    return false;
  }
  const host = u.hostname.toLowerCase().replace(/^www\./, '').replace(/^m\./, '');
  const path = u.pathname.replace(/\/+$/, '') || '/';
  const text = `${title} ${snippet}`;

  // Competitors, freelancers and agencies promoting themselves are not buyers.
  if (isSelfPromo(title, snippet)) return false;

  // Seller CTAs / factory ads disguised as questions are not buyers.
  if (SELLER_CTA_CUE.test(text)) return false;

  // Hashtag stuffing (#a #b) is a promotional-ad tell; genuine buyer posts don't do it.
  const hashtags = text.match(/#\w+/g) || [];
  if (hashtags.length >= 2) return false;

  // Titles starting with promotional emojis or announcement phrases are seller/brand
  // promo posts on any platform ("🚀 Big projects…", "We work with…").
  if (isFacebookPromoTitle(title)) return false;

  // Directories, PDFs, listicles, SEO pages, guides and reviews are not genuine buyer posts.
  if (/\.pdf$/i.test(u.pathname) || /\.pdf$/i.test(path)) return false;
  if (WARM_BLOCKED_WORDS.test(text)) return false;

  // Job ads, hiring posts, press releases and webinars are not buyers.
  if (WARM_NON_BUYER_CUE.test(text)) return false;

  // Require an explicit buyer-seeking phrase in the title or snippet
  // ("i'm looking for", "anyone recommend", "where can i buy", …).
  if (!EXPLICIT_BUYER_INTENT.test(text)) return false;

  const isFacebook = host === 'facebook.com' || host.endsWith('.facebook.com');
  // On Facebook the explicit buyer phrase must be in the title or the first
  // sentence of the snippet — not buried at the end of a business-page post.
  const fbQuestion = isFacebook && EXPLICIT_BUYER_INTENT.test(`${title} ${firstSentence(snippet)}`);

  // --- Direct single-post / thread URLs from every major social platform.
  //     Location coverage is handled by the region-targeted queries
  //     (("USA" OR "UK" OR "Europe")) — genuine buyer posts rarely repeat their
  //     location in the snippet, so a hard location-string check would drop them.
  if (host === 'reddit.com' || host.endsWith('.reddit.com')) {
    return /\/comments\//i.test(path);
  }
  if (host === 'x.com' || host.endsWith('.x.com') || host === 'twitter.com' || host.endsWith('.twitter.com')) {
    return /\/status\/\d+/i.test(path);
  }
  // Facebook: direct single-post URLs only (/posts/, /permalink.php, /share/p/,
  // and direct group posts /groups/<id>/posts/<id>). Multi-post group feeds
  // (group root, /feed, /search, …) are rejected — they show pinned factory ads
  // on top of buyer comments — as are root, profile and page URLs.
  if (isFacebook) {
    const isGroupPost = /^\/groups\/[^/]+\/posts\/[^/]+/i.test(path);
    if (/\/groups\//i.test(path) && !isGroupPost) return false;
    const isDirectPost = isGroupPost
      || /\/posts\//i.test(path)
      || /^\/permalink\.php$/i.test(path)
      || /^\/share\/p\//i.test(path);
    if (!isDirectPost) return false;
    // Reject business-page promo posts: titles starting with promotional emojis
    // or announcement phrases ("Big projects…", "Commercial rooftop…", "We work with…").
    if (isFacebookPromoTitle(title)) return false;
    // The buyer question must appear in the title or the first sentence of the snippet.
    return fbQuestion;
  }
  if (host === 'linkedin.com' || host.endsWith('.linkedin.com')) {
    // LinkedIn posts / feed updates only — NOT /pulse/ articles or profiles.
    if (/\/pulse\//i.test(path)) return false;
    return /\/(?:posts|feed\/update)\//i.test(path);
  }
  if (host === 'instagram.com' || host.endsWith('.instagram.com')) {
    return /^\/(?:p|reel)\/[^/]+/i.test(path);
  }
  if (host === 'tiktok.com' || host.endsWith('.tiktok.com')) {
    return /\/video\/\d+/i.test(path);
  }
  if (host === 'threads.net' || host.endsWith('.threads.net') || host === 'threads.com' || host.endsWith('.threads.com')) {
    return /\/post\/[^/]+/i.test(path);
  }
  if (host === 'bsky.app' || host.endsWith('.bsky.app')) {
    return /^\/profile\/[^/]+\/post\/[^/]+/i.test(path);
  }
  if (host === 'quora.com' || host.endsWith('.quora.com')) {
    // Question pages: /Where-can-I-... or /topic/.../question ; not profiles or search.
    const segments = path.split('/').filter(Boolean);
    if (segments.some((s) => /^(profile|search|topic)$/i.test(s) && segments.length === 1)) return false;
    return /^(where|how|what|why|who|when|can|is|are|do|does|should|which)-/i.test(segments[0] || '')
      || segments.some((s) => /-(?:i|you|we|to|for|in|a|the)-/i.test(s) && s.length > 12);
  }
  if (host === 'houzz.com' || host.endsWith('.houzz.com')) {
    // Discussion threads only — not pro profiles, photos or product pages.
    return /\/discussions\//i.test(path) || /^\/t\//i.test(path) || /\/topic\//i.test(path) || /\/forum\//i.test(path);
  }
  if (host === 'youtube.com' || host.endsWith('.youtube.com')) {
    return (/^\/watch$/i.test(path) && Boolean(u.searchParams.get('v'))) || /^\/shorts\/[^/]+/i.test(path);
  }

  // Web forums / community discussion threads (Shopify Community, UK Business
  // Forums, forum sites, GitHub Discussions, …) — explicit buyer intent,
  // relevance and seller filters have already been applied above.
  const isThreadPath = /\/(?:threads?|discussions?|forums?|topics?)\//i.test(path);
  const isForumHost = /(?:^|\.)(?:.*forum.*|.*community.*|.*discussion.*|.*board.*)$/i.test(host);
  const isForumUrl = isThreadPath
    || (isForumHost && /^\/(?:t|t5)\/[^/]+/i.test(path))
    || /\/community\/discussions\//i.test(path);
  if (isForumUrl) return true;

  // Warm leads only come from the supported social platforms above.
  return false;
}

async function serperSearch(query, tbs) {
  const { serperApiKey, serperUrl } = getConfig();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), SERPER_TIMEOUT_MS);
  const payload = { q: query };
  // Only warm queries pass tbs (date range); cold queries stay unrestricted.
  if (tbs) payload.tbs = tbs;

  try {
    const response = await fetch(serperUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-API-KEY': serperApiKey,
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const text = await response.text();
    let json = null;
    try {
      json = JSON.parse(text);
    } catch {
      /* non-JSON upstream body */
    }

    if (!response.ok) {
      if (response.status === 401 || response.status === 403) {
        throw new HttpError(502, `Serper rejected SERPER_API_KEY (${response.status}). Check SERPER_API_KEY in leadpass/.env.`);
      }
      if (response.status === 429) {
        throw new HttpError(502, 'Serper rate-limited the request (429). Wait a moment and try again.');
      }
      const detail = (json && (json.message || (json.error && (json.error.message || json.error)))) || text.slice(0, 200) || `status ${response.status}`;
      if (/not enough credits|insufficient credits|out of credits|no credits/i.test(String(detail))) {
        throw new HttpError(502, 'Serper is out of credits ("Not enough credits"). Top up your Serper plan at serper.dev or replace SERPER_API_KEY in leadpass/.env, then restart the server.');
      }
      throw new HttpError(502, `Serper error: ${String(detail).slice(0, 200)}`);
    }

    return Array.isArray(json && json.organic) ? json.organic : [];
  } catch (err) {
    if (err instanceof HttpError) throw err;
    if (err && err.name === 'AbortError') {
      throw new HttpError(504, 'Serper took too long to respond. Try again.');
    }
    throw new HttpError(502, `Could not reach Serper at ${serperUrl}. Check SERPER_API_URL and your connection.`);
  } finally {
    clearTimeout(timer);
  }
}

// Tavily expects natural-language queries, not Google boolean syntax. Strip
// site:/inurl:/filetype: operators, parentheses, OR and quotes:
//   'custom gift boxes (usa OR uk) ("looking for" OR "anyone recommend") (site:reddit.com OR site:quora.com)'
//   -> 'custom gift boxes usa uk looking for anyone recommend'
//   '"contact us" "custom corrugated mailers" USA site:*.com inurl:contact'
//   -> 'contact us custom corrugated mailers USA'
function cleanTavilyQuery(query) {
  let q = String(query || '');
  q = q.replace(/(?:-)?(?:site|inurl|allinurl|intitle|allintitle|filetype|related|link):\S+/gi, ' ');
  q = q.replace(/[()]/g, ' ');
  q = q.replace(/\bOR\b/g, ' ');
  q = q.replace(/["“”‘’]/g, ' ');
  return cleanSpaces(q);
}

// Tavily Search (primary provider). Warm queries use include_domains for the
// social platforms and pass days only when ≤30 (qdr:w→7, qdr:m→30; qdr:y omitted);
// cold queries omit both include_domains and days.
async function tavilySearch(query, tbs, options = {}) {
  const { tavilyApiKey, tavilyUrl } = getConfig();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), SERPER_TIMEOUT_MS);
  const warm = Boolean(options && options.warm);
  const payload = {
    api_key: tavilyApiKey,
    query: cleanTavilyQuery(query),
    search_depth: 'basic',
    max_results: TAVILY_MAX_RESULTS,
  };
  if (warm) {
    // Per-query platform targeting; an empty domains array means general web
    // search (used for the forums/communities query).
    const domains = Array.isArray(options && options.domains)
      ? options.domains
      : TAVILY_WARM_INCLUDE_DOMAINS;
    if (domains.length) payload.include_domains = domains;
    // Enforce the selected lead-freshness window by publish date.
    const timeRange = tbs ? TAVILY_TIME_RANGE_BY_RANGE[tbs] : undefined;
    if (timeRange) {
      payload.time_range = timeRange;
      payload.include_published_date = true;
      payload.filter_by_published_date = true;
    }
    const days = tbs ? TAVILY_DAYS_BY_RANGE[tbs] : undefined;
    if (days && days <= 30) payload.days = days;
  }

  try {
    const response = await fetch(tavilyUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${tavilyApiKey}`,
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const text = await response.text();
    let json = null;
    try {
      json = JSON.parse(text);
    } catch {
      /* non-JSON upstream body */
    }

    if (!response.ok) {
      const detailRaw = (json && (json.detail && (json.detail.error || json.detail) || json.message || json.error)) || text.slice(0, 200) || `status ${response.status}`;
      const detail = typeof detailRaw === 'string' ? detailRaw : JSON.stringify(detailRaw);
      if (response.status === 401 || response.status === 403) {
        throw new HttpError(502, `Tavily rejected TAVILY_API_KEY (${response.status}): ${String(detail).slice(0, 160)}. Check TAVILY_API_KEY in leadpass/.env.`);
      }
      if (response.status === 429 || response.status === 432 || response.status === 433) {
        throw new HttpError(502, `Tavily rate/usage limit reached (${response.status}): ${String(detail).slice(0, 160)}`);
      }
      throw new HttpError(502, `Tavily error: ${String(detail).slice(0, 200)}`);
    }

    const results = Array.isArray(json && json.results) ? json.results : [];
    return results.map((r) => {
      const row = {
        title: (r && r.title) || '',
        link: (r && r.url) || '',
        snippet: (r && (r.content || r.snippet)) || '',
      };
      if (r && r.published_date) {
        const parsed = new Date(r.published_date);
        row.date = Number.isNaN(parsed.getTime())
          ? String(r.published_date).slice(0, 10)
          : parsed.toISOString().slice(0, 10);
      }
      return row;
    });
  } catch (err) {
    if (err instanceof HttpError) throw err;
    if (err && err.name === 'AbortError') {
      throw new HttpError(504, 'Tavily took too long to respond. Try again.');
    }
    throw new HttpError(502, `Could not reach Tavily at ${tavilyUrl}. Check TAVILY_API_URL and your connection.`);
  } finally {
    clearTimeout(timer);
  }
}

// Search provider router: Tavily is primary when TAVILY_API_KEY is set;
// Serper is kept only as a secondary fallback when TAVILY_API_KEY is empty.
async function webSearch(query, tbs, options = {}) {
  const { tavilyApiKey } = getConfig();
  if (tavilyApiKey) return tavilySearch(query, tbs, options);
  return serperSearch(query, tbs);
}

// Backup freshness check: reject a dated result older than the selected window
// (Tavily time_range + filter_by_published_date already enforce this upstream).
function isWithinFreshnessWindow(dateText, dateRange, now = Date.now()) {
  if (!dateText) return true;
  const ts = Date.parse(dateText);
  if (Number.isNaN(ts)) return true;
  const maxDays = WARM_MAX_AGE_DAYS[normaliseDateRange(dateRange)] || 30;
  return ts >= now - (maxDays + 1) * 24 * 60 * 60 * 1000;
}

// Max warm results per platform per run. Reddit has the highest concentration of
// real buyers (6), Quora next (4); other platforms stay at 2.
const MAX_WARM_PER_PLATFORM = 2;
const MAX_WARM_PER_REDDIT = 6;
const MAX_WARM_PER_QUORA = 4;
function warmPlatformCap(platform) {
  if (platform === 'Reddit') return MAX_WARM_PER_REDDIT;
  if (platform === 'Quora') return MAX_WARM_PER_QUORA;
  return MAX_WARM_PER_PLATFORM;
}

// Run the 2 clean, broad downstream-buyer fallback queries (individual-region
// based, no restrictive operators) and return filtered cold-lead entries.
// Used both to top up thin cold searches and, after scoring, when every planned
// cold result was discarded (e.g. competitors scored Low) so cold leads never return 0.
async function fetchFallbackColdEntries(coldPlan, input, { limit = MAX_COLD_RESULTS, excludeKeys = new Set() } = {}) {
  if (limit <= 0) return [];
  const queries = buildColdFallbackQueries(coldPlan, input);
  if (!queries.length) return [];

  const outcomes = await Promise.allSettled(queries.map((q) => webSearch(q)));
  const entries = [];
  const seen = new Set(excludeKeys);

  for (const outcome of outcomes) {
    if (entries.length >= limit) break;
    if (outcome.status !== 'fulfilled') continue;
    const rows = Array.isArray(outcome.value) ? outcome.value : [];
    const usable = rows
      .map((row) => ({ row, url: normaliseLink(row && row.link) }))
      .filter(({ row, url }) => url
        && isColdCandidate(url, row.title || '', row.snippet || '', (input && input.businessName) || ''))
      .slice(0, COLD_FALLBACK_PER_QUERY);
    for (const { row, url } of usable) {
      if (entries.length >= limit) break;
      const key = dedupeKey(url);
      if (seen.has(key)) continue;
      seen.add(key);
      const title = asText(row.title, 180) || url;
      const snippet = asText(row.snippet, 320);
      const entry = { id: `cold-fb-${entries.length}`, kind: 'cold', title, url, snippet, fromFallback: true };
      const date = asText(row.date, 60);
      if (date) entry.date = date;
      const fromSnippet = extractContact(`${row.title || ''} ${row.snippet || ''}`);
      entry.contact = { email: fromSnippet.email || '', phone: fromSnippet.phone || '', url: '' };
      entries.push(entry);
    }
  }
  return entries;
}

async function collectLiveResults(warmPlan, coldPlan, input, options = {}) {
  const jobs = [];
  const initialExclude = options && options.excludeKeys;
  const excludeSet = initialExclude instanceof Set
    ? initialExclude
    : new Set(Array.isArray(initialExclude) ? initialExclude : []);
  const resultsPerQuery = Number(options && options.resultsPerQuery) || RESULTS_PER_QUERY;

  // Hard cap: 4 warm queries (grouped platforms) + 2 cold queries = 6 search
  // provider calls per run, so 1,000 free Tavily credits cover ~165 batches.
  buildWarmQueries(warmPlan, input).slice(0, MAX_WARM_QUERIES).forEach((built) => {
    jobs.push({ kind: 'warm', ...built });
  });
  coldPlan.slice(0, MAX_COLD_QUERIES).forEach((item) => {
    const built = buildColdQuery(item);
    if (built) jobs.push({ kind: 'cold', ...built });
  });

  const dateRange = normaliseDateRange(input.dateRange);
  // Product/service relevance stems — a warm candidate must actually mention the
  // user's product or service, not just any buyer question.
  const relevanceTerms = warmRelevanceTerms(input, warmPlan);

  const settled = await Promise.allSettled(
    jobs.map(async (job) => {
      if (job.kind === 'warm') {
        // One query per warm job (4 warm jobs max) with the requested date range
        // (Tavily "days": qdr:w→7, qdr:m→30; qdr:y omits days and include_domains
        // targets the social platforms instead of site: operators in the query).
        const rows = await webSearch(job.query, dateRange, { warm: true, domains: job.domains });
        const usable = rows
          .map((row) => ({ row, url: normaliseLink(row && row.link) }))
          .filter(({ row, url }) => url
            && !excludeSet.has(dedupeKey(url))
            && !isOwnBusiness(row.title || '', row.snippet || '', input.businessName || '')
            && isWithinFreshnessWindow(row.date, dateRange)
            && isWarmRelevant(url, row.title || '', row.snippet || '', relevanceTerms)
            && isWarmCandidate(url, row.title || '', row.snippet || '', input.location || ''))
          .slice(0, resultsPerQuery)
          .map(({ row, url }) => ({ ...row, _url: url, _range: dateRange, _sourceType: job.sourceType || 'Post' }));
        return { kind: job.kind, rows: usable };
      }

      // Cold: one query per cold job (2 cold jobs max), no date range (days omitted).
      const rows = await webSearch(job.query);
      const usable = rows
        .map((row) => ({ row, url: normaliseLink(row && row.link) }))
        .filter(({ row, url }) => url
          && isColdCandidate(url, row.title || '', row.snippet || '', input.businessName || ''))
        .slice(0, resultsPerQuery)
        .map(({ row, url }) => ({ ...row, _url: url }));
      return { kind: job.kind, rows: usable };
    }),
  );

  const batches = [];
  let firstError = null;
  for (const outcome of settled) {
    if (outcome.status === 'fulfilled') {
      batches.push(outcome.value);
    } else {
      if (!firstError) firstError = outcome.reason;
      // Credits / key failures affect every query — surface them instead of
      // silently returning a partial handful of leads.
      if (outcome.reason instanceof HttpError && /credits|API_KEY|rejected SERPER|Tavily/i.test(outcome.reason.message || '')) {
        throw outcome.reason;
      }
    }
  }
  if (!batches.length && firstError) throw firstError;

  const seen = new Set(excludeSet);
  const results = [];
  const counters = { warm: 0, cold: 0 };
  const warmPlatformCounts = {};

  for (const batch of batches) {
    for (const row of batch.rows) {
      const url = (row && row._url) || normaliseLink(row && row.link);
      if (!url) continue;
      const key = dedupeKey(url);
      if (seen.has(key)) continue;
      seen.add(key);

      // Diversity cap: Reddit and Quora up to 5 results each (highest concentration
      // of genuine buyers); X, Facebook, YouTube, Houzz, LinkedIn capped at 2.
      if (batch.kind === 'warm') {
        const platform = platformFromUrl(url);
        const count = warmPlatformCounts[platform] || 0;
        if (count >= warmPlatformCap(platform)) continue;
        warmPlatformCounts[platform] = count + 1;
      }

      const id = `${batch.kind}-${counters[batch.kind]}`;
      counters[batch.kind] += 1;
      const title = asText(row.title, 180) || url;
      const snippet = asText(row.snippet, 320);
      const entry = { id, kind: batch.kind, title, url, snippet };
      // Serper's date field (e.g. "2 days ago" or "Jan 5, 2026") when present.
      // Note: Serper omits `date` on organic results when `tbs` is sent, so warm
      // results also carry the effective date range they were found within.
      const date = asText(row.date, 60);
      if (date) entry.date = date;
      if (batch.kind === 'warm' && row._range) entry.dateRange = row._range;
      // Source Type: 'Comment' when found via a dedicated comment-section query,
      // otherwise 'Post' — drives the Source Type badge in the UI and CSV.
      if (batch.kind === 'warm') entry.sourceType = row._sourceType === 'Comment' ? 'Comment' : 'Post';
      // Capture any email / phone number visible in the post text for both
      // warm and cold leads (warm posts sometimes include "call me on ...").
      const fromSnippet = extractContact(`${row.title || ''} ${row.snippet || ''}`);
      entry.contact = { email: fromSnippet.email || '', phone: fromSnippet.phone || '', url: '' };
      results.push(entry);
    }
  }

  // The 6-query budget (4 warm + 2 cold) is fully spent here — no extra
  // fallback/top-up search calls are made per run.
  return results;
}

// ---------------------------------------------------------------------------
// Merge the AI's scores + messages with the real search results
// ---------------------------------------------------------------------------
// Canonical platform labels derived from the post URL (accurate for display).
const KNOWN_PLATFORMS = new Set(['Reddit', 'X', 'LinkedIn', 'Facebook', 'Quora', 'Houzz', 'Instagram', 'TikTok', 'YouTube', 'Threads', 'Bluesky']);

function platformFromUrl(link) {
  try {
    const host = new URL(link).hostname.toLowerCase().replace(/^www\./, '').replace(/^m\./, '');
    if (host === 'reddit.com' || host.endsWith('.reddit.com')) return 'Reddit';
    if (host === 'x.com' || host.endsWith('.x.com') || host === 'twitter.com' || host.endsWith('.twitter.com')) return 'X';
    if (host === 'facebook.com' || host.endsWith('.facebook.com')) return 'Facebook';
    if (host === 'linkedin.com' || host.endsWith('.linkedin.com')) return 'LinkedIn';
    if (host === 'quora.com' || host.endsWith('.quora.com')) return 'Quora';
    if (host === 'houzz.com' || host.endsWith('.houzz.com')) return 'Houzz';
    if (host === 'instagram.com' || host.endsWith('.instagram.com')) return 'Instagram';
    if (host === 'tiktok.com' || host.endsWith('.tiktok.com')) return 'TikTok';
    if (host === 'youtube.com' || host.endsWith('.youtube.com') || host === 'youtu.be') return 'YouTube';
    if (host === 'threads.net' || host.endsWith('.threads.net') || host === 'threads.com' || host.endsWith('.threads.com')) return 'Threads';
    if (host === 'bsky.app' || host.endsWith('.bsky.app')) return 'Bluesky';
    return host;
  } catch {
    return 'Web';
  }
}

function mergeScored(scored, results, input) {
  const warmScored = Array.isArray(scored && scored.warmLeads) ? scored.warmLeads : [];
  const coldScored = Array.isArray(scored && scored.coldLeads) ? scored.coldLeads : [];
  const byId = new Map();
  for (const item of [...warmScored, ...coldScored]) {
    if (item && typeof item === 'object' && item.id != null) byId.set(String(item.id), item);
  }

  const { businessName: biz, coreOffer: offer, location: loc, industry } = input;

  // Build a human-sounding fallback that references the specific snippet/title,
  // used only when the AI returns nothing (or repeats another row's message).
  const snippetCue = (r) => {
    const raw = cleanSpaces(r.snippet || r.title || '').replace(/^[\s\-–—:.,]+|[\s\-–—:.,]+$/g, '');
    const cut = raw.length > 90 ? raw.slice(0, 88).trimEnd() + '…' : raw;
    return cut;
  };
  const fallbackWarm = (r, variant) => {
    const cue = snippetCue(r);
    const a = cue
      ? `Hi! Saw your post about "${cue}" — ${biz} offers ${offer} in ${loc}, so we can help with exactly that. Happy to share details if you're interested.`
      : `Hi! We're ${biz} — we offer ${offer} in ${loc}. Saw your post and thought this could help: happy to share details if you're interested.`;
    if (variant === 0) return a;
    return `Thanks for sharing "${cue || r.title}"! ${biz} helps with ${offer} in ${loc} — would you like me to send over the options?`;
  };
  const fallbackCold = (r, variant) => {
    const cue = snippetCue(r);
    const a = cue
      ? `Hi — I came across ${r.title} and noticed "${cue}". ${biz} offers ${offer} in ${loc}; would a quick chat be useful for your team?`
      : `Hi — I came across "${r.title}" while looking for ${industry} prospects in ${loc}. ${biz} offers ${offer}. Would a quick chat be useful?`;
    if (variant === 0) return a;
    return `Hi — ${r.title} caught my eye while researching ${industry} in ${loc}${cue ? ` ("${cue}")` : ''}. ${biz} could support your team with ${offer} — worth a short conversation?`;
  };

  const usedWarm = new Set();
  const usedCold = new Set();

  const warmLeads = results
    .filter((r) => r.kind === 'warm')
    .map((r) => {
      const s = byId.get(r.id) || {};
      let msg = asText(s.replyScript, 1200);
      const key = msg.toLowerCase();
      if (!msg || usedWarm.has(key)) {
        let v = 0;
        do { msg = fallbackWarm(r, v); v += 1; } while (usedWarm.has(msg.toLowerCase()) && v < 4);
      }
      usedWarm.add(msg.toLowerCase());
      // Map the platform label accurately from the URL (Reddit, X, Quora/Houzz,
      // YouTube, …); fall back to the AI's label for unknown hosts.
      const urlPlatform = platformFromUrl(r.url);
      const platform = KNOWN_PLATFORMS.has(urlPlatform) || (urlPlatform && urlPlatform !== 'Web')
        ? urlPlatform
        : (asText(s.platform, 60) || urlPlatform);
      return {
        title: r.title,
        url: r.url,
        snippet: r.snippet,
        date: r.date || '',
        dateRange: r.dateRange || '',
        platform,
        sourceType: r.sourceType === 'Comment' ? 'Comment' : 'Post',
        contact: {
          email: (r.contact && r.contact.email) || '',
          phone: (r.contact && r.contact.phone) || '',
          url: (r.contact && r.contact.url) || '',
        },
        intentLevel: normaliseIntent(s.intentLevel),
        replyScript: msg,
      };
    })
    // Keep High and Medium intent genuine buyers; reject only Low-intent off-topic threads.
    .filter((lead) => lead.intentLevel !== 'Low');

  const coldLeads = results
    .filter((r) => r.kind === 'cold')
    .map((r) => {
      const s = byId.get(r.id) || {};
      let msg = asText(s.outreachMessage, 1200);
      const key = msg.toLowerCase();
      if (!msg || usedCold.has(key)) {
        let v = 0;
        do { msg = fallbackCold(r, v); v += 1; } while (usedCold.has(msg.toLowerCase()) && v < 4);
      }
      usedCold.add(msg.toLowerCase());
      return {
        title: r.title,
        url: r.url,
        snippet: r.snippet,
        date: r.date || '',
        contact: {
          email: (r.contact && r.contact.email) || '',
          phone: (r.contact && r.contact.phone) || '',
          url: (r.contact && r.contact.url) || '',
        },
        intentLevel: normaliseIntent(s.intentLevel),
        outreachMessage: msg,
      };
    })
    // Keep only High and Medium intent cold prospects — Low-intent results
    // (competitors who make/sell the same product/service, poor fits) never reach the UI or CSV.
    .filter((lead) => lead.intentLevel !== 'Low');

  const rank = { High: 0, Medium: 1, Low: 2 };
  const sortRows = (rows) => rows.slice().sort((a, b) => (rank[a.intentLevel] ?? 1) - (rank[b.intentLevel] ?? 1));
  return { warmLeads: sortRows(warmLeads), coldLeads: sortRows(coldLeads) };
}

// ---------------------------------------------------------------------------
// Full pipeline
// ---------------------------------------------------------------------------
// Deterministic query plan used when the AI provider is unavailable (e.g. every
// free model is rate-limited 429). Warm queries come from buildWarmQueries with
// an empty plan (industry / coreOffer fallback); cold queries target generic
// local businesses so a run still returns live leads for inspection/testing.
function buildFallbackPlan(input) {
  const location = cleanSpaces(input && input.location);
  const city = cleanSpaces(location.split(',')[0]) || location;
  const where = city || '';
  const coldPlan = [
    { targetProfile: 'Local businesses', searchQuery: cleanSpaces(`local businesses ${where} contact us`) },
    { targetProfile: 'Companies', searchQuery: cleanSpaces(`companies ${where} email`) },
    { targetProfile: 'Organisations', searchQuery: cleanSpaces(`organisations ${where} contact`) },
  ].filter((item) => item.searchQuery);
  return { warmPlan: [], coldPlan };
}

// Warm auto-widen: if fewer than 6 warm leads survive the requested window
// (typically qdr:m Past month), run a second pass with qdr:y (Past year) using
// broader buyer synonyms and top up to 6–10 genuine High/Medium buyers.
const MIN_WARM_RESULTS = 6;
const MAX_WARM_TOTAL = 10;
const WIDEN_WARM_DATE_RANGE = 'qdr:y';
const WIDEN_WARM_RESULTS_PER_QUERY = 8;

async function generateLeads(input) {
  const { serperApiKey, tavilyApiKey } = getConfig();
  if (!tavilyApiKey && !serperApiKey) {
    throw new HttpError(500, 'No search provider configured. Add TAVILY_API_KEY (or SERPER_API_KEY) to leadpass/.env and restart the server.');
  }

  // 1. Ask the AI for warm keywords and cold search queries. If the AI provider
  //    is unavailable (429 on every free model, timeout, bad JSON…), fall back to
  //    a deterministic query plan instead of failing the whole run.
  let warmPlan = [];
  let coldPlan = [];
  let aiPlanOk = false;
  try {
    const planRaw = await callChatModel({ system: SYSTEM_PROMPT, user: buildUserPrompt(input), maxTokens: 4000 });
    const plan = normaliseQueryPlan(planRaw);
    warmPlan = plan.warmPlan;
    coldPlan = plan.coldPlan;
    aiPlanOk = Boolean(warmPlan.length || coldPlan.length);
  } catch (err) {
    // Missing/invalid API key (500) is a configuration error — surface it.
    if (err instanceof HttpError && err.status === 500) throw err;
    console.warn(`[leadpass] AI query plan unavailable (${err && err.message}); using deterministic fallback plan.`);
  }
  if (!warmPlan.length && !coldPlan.length) {
    const fallback = buildFallbackPlan(input);
    warmPlan = fallback.warmPlan;
    coldPlan = fallback.coldPlan;
  } else if (!coldPlan.length) {
    coldPlan = buildFallbackPlan(input).coldPlan;
  }

  // 2. Search the live web with the 6-query budget: 4 warm + 2 cold, deduplicated.
  const results = await collectLiveResults(warmPlan, coldPlan, input);
  if (!results.length) {
    throw new HttpError(502, 'The search provider returned no live results for these queries. Try again or make the location / niche more specific.');
  }

  // 2b. Enrich cold results with real contacts (email / phone / contact page)
  //     by fetching each company's site in parallel (5s timeout per site).
  await enrichColdContacts(results.filter((r) => r.kind === 'cold'));

  // 3. Ask the AI to score each real result and write a message tailored to its URL.
  //    If scoring is unavailable, mergeScored falls back to Medium intent and
  //    template messages that reference each result's title/snippet.
  let scoredRaw = {};
  if (aiPlanOk) {
    try {
      scoredRaw = await callChatModel({
        system: SCORING_SYSTEM_PROMPT,
        user: buildScoringPrompt(input, results),
        maxTokens: 4000,
        temperature: 0.5,
      });
    } catch (err) {
      if (err instanceof HttpError && err.status === 500) throw err;
      console.warn(`[leadpass] AI scoring unavailable (${err && err.message}); using deterministic fallback messages.`);
      scoredRaw = {};
    }
  }

  // 4. Merge real results (title / url / snippet) with scores and messages.
  //    Search usage stays at the 6-query cap (4 warm + 2 cold) — no extra
  //    widen/top-up search passes.
  return mergeScored(scoredRaw, results, input);
}

// ---------------------------------------------------------------------------
// HTTP server
// ---------------------------------------------------------------------------
const app = express();
app.disable('x-powered-by');

// Permissive CORS for the API so the page also works if opened via file://
app.use('/api', (req, res, next) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (req.method === 'OPTIONS') return res.sendStatus(204);
  next();
});

app.use(express.json({ limit: '32kb' }));

app.get('/api/health', (req, res) => {
  const { apiKey, baseUrl, model, serperApiKey, serperUrl, tavilyApiKey, tavilyUrl } = getConfig();
  res.json({
    ok: true,
    configured: Boolean(apiKey),
    model,
    baseUrl: chatCompletionsUrl(baseUrl),
    searchProvider: tavilyApiKey ? 'tavily' : 'serper',
    tavilyConfigured: Boolean(tavilyApiKey),
    tavilyUrl,
    serperConfigured: Boolean(serperApiKey),
    serperUrl,
  });
});

app.post('/api/generate-leads', async (req, res, next) => {
  try {
    const body = req.body;
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      throw new HttpError(400, 'Request body must be a JSON object.');
    }

    const input = {};
    const missing = [];
    for (const { key } of FIELDS) {
      const value = typeof body[key] === 'string' ? body[key].trim().replace(/\s+/g, ' ') : '';
      if (!value) {
        missing.push(key);
      } else if (value.length > MAX_FIELD_LENGTH) {
        throw new HttpError(400, `${key} must be ${MAX_FIELD_LENGTH} characters or fewer.`);
      }
      input[key] = value;
    }
    if (missing.length) {
      throw new HttpError(400, `Missing required field${missing.length > 1 ? 's' : ''}: ${missing.join(', ')}.`);
    }

    // Optional: 'qdr:w' | 'qdr:m' | 'qdr:y' (default 'qdr:m'). Anything else falls back to the default.
    input.dateRange = normaliseDateRange(body.dateRange);

    const leads = await generateLeads(input);
    res.json(leads);
  } catch (err) {
    next(err);
  }
});

// Static frontend (index.html, styles.css)
app.use(express.static(__dirname, { index: 'index.html', extensions: ['html'] }));

app.use((req, res, next) => {
  if (req.path.startsWith('/api/')) {
    return res.status(404).json({ error: 'Not found.' });
  }
  next();
});

// Central error handler — always JSON for /api
app.use((err, req, res, next) => {
  if (err instanceof HttpError) {
    return res.status(err.status).json({ error: err.message });
  }
  if (err && err.type === 'entity.parse.failed') {
    return res.status(400).json({ error: 'Request body must be valid JSON.' });
  }
  if (err && err.type === 'entity.too.large') {
    return res.status(413).json({ error: 'Request body is too large.' });
  }
  console.error('[leadpass] unexpected error:', err);
  if (res.headersSent) return next(err);
  res.status(500).json({ error: 'Unexpected server error.' });
});

if (require.main === module) {
  app.listen(PORT, () => {
    const { apiKey, baseUrl, model, serperApiKey, serperUrl, tavilyApiKey, tavilyUrl } = getConfig();
    console.log(`LeadPass running at http://localhost:${PORT}`);
    console.log(`  Model:    ${model}`);
    console.log(`  Endpoint: ${chatCompletionsUrl(baseUrl)}`);
    console.log(`  API_KEY:  ${apiKey ? 'set' : 'MISSING — add API_KEY to leadpass/.env'}`);
    console.log(`  Tavily:   ${tavilyApiKey ? `set (${tavilyUrl})` : 'not set'}`);
    console.log(`  Serper:   ${serperApiKey ? `set (${serperUrl})` : 'not set'}`);
    console.log(`  Search:   ${tavilyApiKey ? 'Tavily (primary)' : (serperApiKey ? 'Serper (fallback)' : 'none — add TAVILY_API_KEY or SERPER_API_KEY')}`);
  });
}

module.exports = {
  app,
  callChatModel,
  FALLBACK_MODELS,
  MAX_MODEL_RETRIES,
  chatCompletionsUrl,
  parseModelJson,
  normaliseLink,
  dedupeKey,
  normaliseDateRange,
  buildWarmQueries,
  warmQueryTerms,
  warmRelevanceTerms,
  isWarmRelevant,
  locationTerms,
  WARM_PLATFORMS,
  warmPlatformCap,
  MAX_WARM_PER_PLATFORM,
  MAX_WARM_PER_REDDIT,
  MAX_WARM_PER_QUORA,
  MIN_WARM_RESULTS,
  MAX_WARM_TOTAL,
  platformFromUrl,
  buildColdQuery,
  locationRegions,
  cleanBuyerIndustry,
  buildColdFallbackQueries,
  isWarmCandidate,
  isColdCandidate,
  isOwnBusiness,
  extractContact,
  extractEmails,
  extractPhones,
  pickBestEmail,
  pickBestPhone,
  isGoodEmail,
  htmlToText,
  findContactPage,
  scrapeSiteContact,
  enrichColdContacts,
  shouldEnrich,
  collectLiveResults,
  tavilySearch,
  cleanTavilyQuery,
  isWithinFreshnessWindow,
  webSearch,
  fetchFallbackColdEntries,
  MAX_WARM_QUERIES,
  MAX_COLD_QUERIES,
  buildFallbackPlan,
  mergeScored,
  generateLeads,
};
