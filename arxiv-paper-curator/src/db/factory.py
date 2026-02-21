import logging
import os
from pathlib import Path
from typing import Optional, Set

from sqlalchemy.engine.url import URL, make_url

from src.config import get_settings
from src.db.interfaces.base import BaseDatabase
from src.db.interfaces.postgresql import PostgreSQLDatabase
from src.schemas.database.config import PostgreSQLSettings

logger = logging.getLogger(__name__)

CONTAINER_MARKERS = (Path("/.dockerenv"), Path("/run/.containerenv"))
DOCKER_TRUE_VALUES = {"1", "true", "yes", "on"}
CONTAINER_ONLY_HOSTS: Set[str] = {"postgres", "rag-postgres"}


def _running_in_container() -> bool:
    """Detect if the current process is running inside a container."""
    env_flag = os.getenv("RUNNING_IN_DOCKER")
    if env_flag is not None:
        return env_flag.strip().lower() in DOCKER_TRUE_VALUES

    return any(marker.exists() for marker in CONTAINER_MARKERS)


def _resolve_database_url_for_env(database_url: str) -> str:
    """Resolve the database host when running outside Docker."""
    try:
        parsed: URL = make_url(database_url)
    except Exception:
        # If SQLAlchemy can't parse the URL, return it unchanged.
        logger.debug("Unable to parse database URL '%s' for host resolution", database_url)
        return database_url

    if _running_in_container():
        return database_url

    host_override_url = os.getenv("HOST_POSTGRES_DATABASE_URL")
    if host_override_url:
        override = host_override_url.strip()
        if override:
            logger.info("Using HOST_POSTGRES_DATABASE_URL override for local execution")
            return override

    host = (parsed.host or "").lower()
    if host not in CONTAINER_ONLY_HOSTS:
        return database_url

    def _env_override(name: str, *, allow_empty: bool = False) -> Optional[str]:
        value = os.getenv(name)
        if value is None:
            return None
        if allow_empty:
            return value
        value = value.strip()
        return value or None

    fallback_host = _env_override("HOST_POSTGRES_HOST") or "localhost"
    fallback_port_value = _env_override("HOST_POSTGRES_PORT")
    user_override = _env_override("HOST_POSTGRES_USER")
    password_override = _env_override("HOST_POSTGRES_PASSWORD", allow_empty=True)
    database_override = _env_override("HOST_POSTGRES_DB")

    update_kwargs = {"host": fallback_host or "localhost"}
    if user_override is not None:
        update_kwargs["username"] = user_override
    if password_override:
        update_kwargs["password"] = password_override
    if database_override is not None:
        update_kwargs["database"] = database_override

    updated = parsed.set(**update_kwargs)

    if fallback_port_value:
        try:
            fallback_port = int(fallback_port_value)
            updated = updated.set(port=fallback_port)
        except ValueError:
            logger.warning("HOST_POSTGRES_PORT='%s' is not a valid integer. Keeping existing port.", fallback_port_value)

    logger.info(
        "Resolved PostgreSQL host '%s' to '%s'%s for local execution",
        host,
        updated.host,
        f":{updated.port}" if updated.port else "",
    )

    return updated.render_as_string(hide_password=False)


def make_database() -> BaseDatabase:
    """Factory function to create a database instance.

    :returns: An instance of the database
    :rtype: BaseDatabase
    """
    # Get settings from centralized config
    settings = get_settings()

    # Create PostgreSQL config from settings
    resolved_database_url = _resolve_database_url_for_env(settings.postgres_database_url)

    config = PostgreSQLSettings(
        database_url=resolved_database_url,
        echo_sql=settings.postgres_echo_sql,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
    )

    database = PostgreSQLDatabase(config=config)
    database.startup()
    return database
