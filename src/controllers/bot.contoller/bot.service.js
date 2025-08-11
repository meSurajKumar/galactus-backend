import { MongoDBAtlasVectorSearch } from '@langchain/mongodb';
import { ChatPromptTemplate, MessagesPlaceholder } from '@langchain/core/prompts';
import { createHistoryAwareRetriever } from 'langchain/chains/history_aware_retriever';
import { createStuffDocumentsChain } from "langchain/chains/combine_documents";
import { createRetrievalChain } from "langchain/chains/retrieval";
import { HumanMessage, AIMessage } from "@langchain/core/messages";

import AppError from "../../middlewares/AppError.js";
import { apiResponse, errorMessages } from '../../common/apiResponse.js';
import { model, embedings, client, connectDb, customSearch, refineWithWeb, SYSTEM_PROMPT } from '../../common/utils.js'
import envVariables from "../../common/envConfig.js";
const { MONGODB_COLLECTION_NAME, MONGODB_SEARCH_INDEX_NAME } = envVariables;


class BotService {

    createVectorEmbedings = async (request) => {
        try {
            const { body } = request;
            const { rawData } = body;
            const db = await connectDb();
            const collection = db.collection(MONGODB_COLLECTION_NAME);
            const createStore = await embedings.embedQuery(rawData);
            const doc = {
                indexName: MONGODB_SEARCH_INDEX_NAME,
                textKey: rawData,
                embeddingKey: createStore
            }
            const result = await collection.insertOne(doc);
            return { message: apiResponse.EMBEDDINGS_GENERATED.message, statusCode: apiResponse.EMBEDDINGS_GENERATED.statusCode, apiCode: apiResponse.EMBEDDINGS_GENERATED.apiCode, data: rawData }
        } catch (error) {
            throw new AppError(error.message, errorMessages.ERROR_IN_EMBEDDINGS_GENERATION.apiCode, errorMessages.ERROR_IN_EMBEDDINGS_GENERATION.statusCode);
        } finally {
            await client.close();
        }
    };

    getBotResponse = async (request) => {
        try {
          const { question, chatHistoryData = [], websearch = false } = request.body;
      
          // Build chat history as array of simple messages
          const chatHistory = chatHistoryData.flatMap(turn => [
            { role: 'user', content: turn.User },
            { role: 'assistant', content: turn.AI }
          ]);
      
          // 1. Greeting handling
          const greeting = question.trim().toLowerCase();
          const greetingsSet = new Set(['hi', 'hello', 'hey', 'hlo', 'how are you', "what's up"]);
          if (!websearch && greetingsSet.has(greeting)) {
            const greetReply = `Hello! How can I help you today?`;
            return {
              message: apiResponse.RESPONSE_RECEIVED.message,
              statusCode: apiResponse.RESPONSE_RECEIVED.statusCode,
              apiCode: apiResponse.RESPONSE_RECEIVED.apiCode,
              data: { answer: greetReply }
            };
          }
      
          // 2. Web search branch
          if (websearch) {
            const webResults = await customSearch(question);
            const { answer, imageUrls, otherUrls } = await refineWithWeb(webResults, chatHistory);
            return {
              message: apiResponse.RESPONSE_RECEIVED.message,
              statusCode: apiResponse.RESPONSE_RECEIVED.statusCode,
              apiCode: apiResponse.RESPONSE_RECEIVED.apiCode,
              data: { answer: answer || "I don't know.", imageUrls, otherUrls }
            };
          }
      
          // 3. Default LLM response using internal knowledge
          const messages = [
            { role: 'system', content: SYSTEM_PROMPT },
            ...chatHistory,
            { role: 'user', content: question }
          ];
      
          const aiRes = await model.invoke(messages);
          let finalAnswer = aiRes.content.trim();
      
          if (!finalAnswer || finalAnswer.toLowerCase().includes("i don't know")) {
            finalAnswer = "I don't know.";
          }
      
          return {
            message: apiResponse.RESPONSE_RECEIVED.message,
            statusCode: apiResponse.RESPONSE_RECEIVED.statusCode,
            apiCode: apiResponse.RESPONSE_RECEIVED.apiCode,
            data: { answer: finalAnswer }
          };
        } catch (error) {
          throw new AppError(
            error.message,
            errorMessages.ERROR_IN_RESPONSE.apiCode,
            errorMessages.ERROR_IN_RESPONSE.statusCode
          );
        }
      };
      
}


const botService = new BotService();
export default botService;
