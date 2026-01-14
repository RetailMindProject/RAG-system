from ..LLMInterface import LLMInterface
from ..LLMEnums import OpenAIEnums
from openai import OpenAI
import logging

class OpenAIProvider(LLMInterface):

    def __init__(self, api_key: str, api_url: str=None,
                       api_timeout: int | float = 30,
                       default_input_max_characters: int=1000,
                       default_generation_max_output_tokens: int=1000,
                       default_generation_temperature: float=0.1):
        
        self.api_key = api_key
        self.api_url = api_url
        self.api_timeout = api_timeout

        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id = None

        self.embedding_model_id = None
        self.embedding_size = None

        self.client = OpenAI(
            api_key = self.api_key,
            base_url = self.api_url if self.api_url and len(self.api_url) else None,
            timeout = self.api_timeout,
        )

        self.enums = OpenAIEnums
        self.logger = logging.getLogger(__name__)

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str):
        return text[:self.default_input_max_characters].strip()

    def generate_text(self, prompt: str, chat_history: list=[], max_output_tokens: int=None,
                            temperature: float = None):
        
        if not self.client:
            self.logger.error("OpenAI client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Generation model for OpenAI was not set")
            return None
        
        max_output_tokens = max_output_tokens if max_output_tokens else self.default_generation_max_output_tokens
        temperature = temperature if temperature else self.default_generation_temperature

        chat_history.append(
            self.construct_prompt(prompt=prompt, role=OpenAIEnums.USER.value)
        )

        try:
            response = self.client.chat.completions.create(
                model = self.generation_model_id,
                messages = chat_history,
                max_tokens = max_output_tokens,
                temperature = temperature
            )
        except Exception as exc:
            # Enhanced error logging for OpenAI-compatible
            error_type = type(exc).__name__
            error_msg = str(exc)
            
            status_code = None
            error_code = None
            body_preview = ""
            
            # Try to extract error details from OpenAI exception
            if hasattr(exc, 'status_code'):
                status_code = exc.status_code
            if hasattr(exc, 'response'):
                if hasattr(exc.response, 'status_code'):
                    status_code = exc.response.status_code
                if hasattr(exc.response, 'text'):
                    body_preview = str(exc.response.text)[:500]
            if hasattr(exc, 'code'):
                error_code = exc.code
            
            from helpers.debug_http import safe_url, safe_body_preview
            api_url_safe = safe_url(str(self.api_url)) if self.api_url else "default"
            
            self.logger.error(f"OpenAI generate_text failed: provider=OPENAI status={status_code} code={error_code} model={self.generation_model_id} api_url={api_url_safe} timeout={self.api_timeout} error_type={error_type} error='{error_msg[:300]}' body_preview='{safe_body_preview(body_preview, limit=200)}'")
            self.logger.exception("OpenAI generate_text exception details")
            return None

        if not response or not response.choices or len(response.choices) == 0 or not response.choices[0].message:
            self.logger.error("Error while generating text with OpenAI")
            return None

        return response.choices[0].message.content


    def embed_text(self, text: str, document_type: str = None):
        
        if not self.client:
            self.logger.error("OpenAI client was not set")
            return None

        if not self.embedding_model_id:
            self.logger.error("Embedding model for OpenAI was not set")
            return None
        
        try:
            response = self.client.embeddings.create(
                model = self.embedding_model_id,
                input = text,
            )
        except Exception as exc:
            self.logger.exception("OpenAI embed_text failed: %s", exc)
            return None

        if not response or not response.data or len(response.data) == 0 or not response.data[0].embedding:
            self.logger.error("Error while embedding text with OpenAI")
            return None

        return response.data[0].embedding

    def construct_prompt(self, prompt: str, role: str):
        return {
            "role": role,
            "content": self.process_text(prompt)
        }
    


    