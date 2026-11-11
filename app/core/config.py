from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_api_key: SecretStr
    llm_temperature: float = 0.3
    llm_timeout: float = 60
    llm_structured_output_method: Literal[
        "function_calling", "json_schema", "json_mode"
    ] = "function_calling"
    llm_extra_body: dict[str, Any] | None = None
    history_token_budget: int = Field(default=2000, gt=0)
    shop_name: str = "Acme Store"
    agent_name: str = "Ava"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
