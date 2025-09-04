import requests
import logging

class GenAIWrapperServiceIntegrationChatLlama32:
    def __init__(self, config):
        self.llama32Logger = logging.getLogger("com.genai.llama32Chat")
        self.LLAMA_URL = config.get("DEFAULT", "LLAMA_URL", fallback="http://localhost:11434/")
        self.LLAMA_MODEL = config.get("DEFAULT", "LLAMA_MODEL", fallback="llama3.2:3b")

    def askQuestion(self, context, question):
        """
        Generates responses using the Llama 3.2 3B model.
        Args:
            context (str): The context or document content for RAG.
            question (str): The user's question.
        Returns:
            dict: A dict containing the response or an error message.
        """
        genaiChatEndpoint = f"{self.LLAMA_URL}api/generate"
        result = {}
        
        try:
            # Create a prompt combining context and question
            prompt = f"""Context: {context}

Question: {question}

Please provide a comprehensive answer based on the given context. If the answer is not available in the context, please state that clearly."""

            payload = {
                "model": self.LLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "top_k": 40
                }
            }
            
            self.llama32Logger.info(f"Llama 3.2 3B Chat Request - Model: {self.LLAMA_MODEL}")
            self.llama32Logger.info(f"Question: {question}")
            self.llama32Logger.info(f"Context length: {len(context)} chars")

            response = requests.post(
                genaiChatEndpoint,
                headers={"Content-Type": "application/json"},
                json=payload,
                verify=False,
                timeout=120  # 2 minute timeout for larger models
            )
            
            status_code = response.status_code
            if status_code == 200:
                responseData = response.json()
                self.llama32Logger.info(f"Llama 3.2 3B Chat Response received successfully")
                
                # Extract the response text
                if "response" in responseData:
                    answer = responseData["response"]
                    result["response"] = answer
                    result["status_code"] = 200
                else:
                    result["error"] = "No response field in API response"
                    result["status_code"] = 500
            else:
                errorResponse = response.text
                self.llama32Logger.error(f"Llama 3.2 3B Chat Error - Status: {status_code}, Response: {errorResponse}")
                result["error"] = f"Error: {status_code}, {errorResponse}"
                result["status_code"] = status_code
                
        except requests.exceptions.Timeout:
            error_msg = "Request timeout - Llama 3.2 3B model took too long to respond"
            self.llama32Logger.error(error_msg)
            result["error"] = error_msg
            result["status_code"] = 408
        except Exception as e:
            error_msg = f"Exception in Llama 3.2 3B chat: {str(e)}"
            self.llama32Logger.error(error_msg)
            result["error"] = error_msg
            result["status_code"] = 500
            
        return result

    def simpleChat(self, question):
        """
        Simple chat without context using Llama 3.2 3B model.
        Args:
            question (str): The user's question.
        Returns:
            dict: A dict containing the response or an error message.
        """
        genaiChatEndpoint = f"{self.LLAMA_URL}api/generate"
        result = {}
        
        try:
            payload = {
                "model": self.LLAMA_MODEL,
                "prompt": question,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "top_k": 40
                }
            }
            
            self.llama32Logger.info(f"Llama 3.2 3B Simple Chat Request: {question}")

            response = requests.post(
                genaiChatEndpoint,
                headers={"Content-Type": "application/json"},
                json=payload,
                verify=False,
                timeout=120
            )
            
            status_code = response.status_code
            if status_code == 200:
                responseData = response.json()
                self.llama32Logger.info(f"Llama 3.2 3B Simple Chat Response received successfully")
                
                if "response" in responseData:
                    answer = responseData["response"]
                    result["response"] = answer
                    result["status_code"] = 200
                else:
                    result["error"] = "No response field in API response"
                    result["status_code"] = 500
            else:
                errorResponse = response.text
                self.llama32Logger.error(f"Llama 3.2 3B Simple Chat Error: {status_code}, {errorResponse}")
                result["error"] = f"Error: {status_code}, {errorResponse}"
                result["status_code"] = status_code
                
        except Exception as e:
            error_msg = f"Exception in Llama 3.2 3B simple chat: {str(e)}"
            self.llama32Logger.error(error_msg)
            result["error"] = error_msg
            result["status_code"] = 500
            
        return result

    @staticmethod
    def main():
        """Test the Llama 3.2 3B chat service"""
        import configparser
        config = configparser.ConfigParser()
        config['DEFAULT'] = {
            "LLAMA_URL": "http://localhost:11434/",
            "LLAMA_MODEL": "llama3.2:3b"
        }
        
        try:
            service = UltimatixGenAIWrapperServiceIntegrationChatLlama32(config)
            
            # Test simple chat
            question = "What is artificial intelligence?"
            result = service.simpleChat(question)
            print("Simple chat result:", result)
            
            # Test RAG chat
            context = "Artificial Intelligence is a field of computer science that aims to create machines that can perform tasks that typically require human intelligence."
            rag_question = "What is AI based on the given context?"
            rag_result = service.askQuestion(context, rag_question)
            print("RAG chat result:", rag_result)
            
        except Exception as e:
            print(f"Test failed: {str(e)}")

# Uncomment below to run main for testing
# if __name__ == "__main__":
#     UltimatixGenAIWrapperServiceIntegrationChatLlama32.main()
