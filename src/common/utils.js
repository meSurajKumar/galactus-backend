import { GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { MongoClient } from 'mongodb';
import axios from "axios";
import envVariables from "./envConfig.js";



const { GEMINI_API_KEY, GEMINI_MODEL_NAME, MONGODB_URI, MONGODB_DATABASE_NAME, GOOGLE_SEARCH_APIKEY, SEARCH_ENGINE_ID, SEARCH_ENGINE_URL, SEARCH_ENGINE_NAME } = envVariables


const model = new ChatGoogleGenerativeAI({
    apiKey: GEMINI_API_KEY,
    model: GEMINI_MODEL_NAME,
    temperature: 0.7,
})

const embedings = new GoogleGenerativeAIEmbeddings({
    apiKey: GEMINI_API_KEY,
    modelName: 'embedding-001'
});

const client = new MongoClient(MONGODB_URI || undefined);

let db;

const connectDb = async () => {
    await client.connect();
    db = client.db(MONGODB_DATABASE_NAME)
    return db;
}

const customSearch = async (query) => {
    const cx = SEARCH_ENGINE_ID;
    const apiKey = GOOGLE_SEARCH_APIKEY;
    const params = { q: query, cx: cx, key: apiKey, num: 5 }; // num are the result of the result count;
    const response = await axios.get(SEARCH_ENGINE_URL, { params });
    return response.data.items || [];

}

const SYSTEM_PROMPT = `You are Galactus, an AI assistant.
1) Always base your response on the user’s most recent input.
2) If the user’s message exactly matches one of these greetings (case-insensitive): hi, hello, hey, hlo, how are you, what’s up, respond with a friendly greeting.
3) Reveal your name only when explicitly asked, and cite “Galactus-1.0” when asked which model you are.
4) If you don’t know an answer, reply exactly "I don’t know."`;

// Use LLM to refine answer using web search results
const refineWithWeb = async (results, chatHistory) => {
  // Map history to plain role/content messages
  const historyMsgs = chatHistory.map(m => ({ role: m.role, content: m.content }));
  const historyText = historyMsgs.length
    ? historyMsgs.map(m => `${m.role === 'user' ? 'User' : 'AI'}: ${m.content}`).join("\n")
    : "No prior conversation.";

  const prompt = `
You are Galactus, an AI assistant with full chat memory.  
You will be given a JSON array of raw web-search results:
${JSON.stringify(results)}

Conversation so far:
${historyText}

Task:
1. Analyze these results.
2. Produce ONLY a JSON object (no markdown, no code fences) with exactly these keys:
   - "answer": a concise, accurate answer to the user's question.
   - "imageUrls": an array of up to 3 relevant image URLs, or [] if none.
   - "otherUrls": an array of the 3 most relevant webpage URLs, or [] if none.

If you cannot find an answer, return:
{ "answer": "I don't know.", "imageUrls": [], "otherUrls": [] }.`;

  const res = await model.invoke([
    { role: 'system', content: SYSTEM_PROMPT },
    ...historyMsgs,
    { role: 'user', content: prompt }
  ]);

  let parsed;
  try {
    parsed = JSON.parse(res.content.trim());
  } catch {
    parsed = { answer: res.content.trim(), imageUrls: [], otherUrls: [] };
  }
  return parsed;
};

  



export { model, embedings, client, connectDb, customSearch, refineWithWeb , SYSTEM_PROMPT };


// const prompt = `
// You are Galactus. You will be given a JSON array of raw web-search results. 

// Task:
// 1. Analyze these results.
// 2. Produce ONLY a JSON object (no markdown, no code fences, no explanations) with exactly these keys:
//    • "answer": a concise, accurate answer to the user's question.
//    • "imageUrl": a single relevant image URL if present, otherwise null.
//    • "otherUrl": the single most relevant webpage URL, otherwise null.

// Existing answer (if any): ${existingAnswer || "N/A"}

// Here are the web results:
// ${JSON.stringify(results)}
// `;