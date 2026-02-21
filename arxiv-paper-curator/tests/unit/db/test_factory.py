from sqlalchemy.engine.url import make_url

from src.db.factory import _resolve_database_url_for_env


def test_resolve_database_url_uses_localhost_when_not_in_docker(monkeypatch):
    monkeypatch.setenv("RUNNING_IN_DOCKER", "false")
    monkeypatch.delenv("HOST_POSTGRES_HOST", raising=False)
    monkeypatch.delenv("HOST_POSTGRES_PORT", raising=False)

    original = "postgresql+psycopg2://rag_user:rag_password@postgres:5432/rag_db"
    resolved = make_url(_resolve_database_url_for_env(original))

    assert resolved.host == "localhost"
    assert resolved.port == 5432


def test_resolve_database_url_keeps_host_inside_docker(monkeypatch):
    monkeypatch.setenv("RUNNING_IN_DOCKER", "true")
    original = "postgresql+psycopg2://rag_user:rag_password@postgres:5432/rag_db"
    resolved = make_url(_resolve_database_url_for_env(original))

    assert resolved.host == "postgres"
    assert resolved.port == 5432


def test_resolve_database_url_ignores_unknown_hosts(monkeypatch):
    monkeypatch.setenv("RUNNING_IN_DOCKER", "false")
    custom_host_url = "postgresql://rag_user:rag_password@db.internal:5432/rag_db"
    resolved = make_url(_resolve_database_url_for_env(custom_host_url))

    assert resolved.host == "db.internal"
    assert resolved.port == 5432


def test_resolve_database_url_applies_custom_host_and_port(monkeypatch):
    monkeypatch.setenv("RUNNING_IN_DOCKER", "false")
    monkeypatch.setenv("HOST_POSTGRES_HOST", "db.local")
    monkeypatch.setenv("HOST_POSTGRES_PORT", "15432")

    original = "postgresql://rag_user:rag_password@postgres:5432/rag_db"
    resolved = make_url(_resolve_database_url_for_env(original))

    assert resolved.host == "db.local"
    assert resolved.port == 15432
    assert resolved.username == "rag_user"
    assert resolved.database == "rag_db"
    assert resolved.password == "rag_password"


def test_resolve_database_url_applies_user_and_db_overrides(monkeypatch):
    monkeypatch.setenv("RUNNING_IN_DOCKER", "false")
    monkeypatch.setenv("HOST_POSTGRES_HOST", "localhost")
    monkeypatch.setenv("HOST_POSTGRES_USER", "local_user")
    monkeypatch.setenv("HOST_POSTGRES_PASSWORD", "super-secret")
    monkeypatch.setenv("HOST_POSTGRES_DB", "local_db")

    original = "postgresql://rag_user:rag_password@postgres:5432/rag_db"
    resolved = make_url(_resolve_database_url_for_env(original))

    assert resolved.username == "local_user"
    assert resolved.password == "super-secret"
    assert resolved.database == "local_db"
    assert resolved.host == "localhost"


def test_resolve_database_url_ignores_empty_password_override(monkeypatch):
    monkeypatch.setenv("RUNNING_IN_DOCKER", "false")
    monkeypatch.setenv("HOST_POSTGRES_HOST", "localhost")
    monkeypatch.setenv("HOST_POSTGRES_USER", "local_user")
    monkeypatch.setenv("HOST_POSTGRES_PASSWORD", "")

    original = "postgresql://rag_user:rag_password@postgres:5432/rag_db"
    resolved = make_url(_resolve_database_url_for_env(original))

    # Username override applies, but password stays original because override was empty
    assert resolved.username == "local_user"
    assert resolved.password == "rag_password"


def test_resolve_database_url_respects_full_override(monkeypatch):
    monkeypatch.setenv("RUNNING_IN_DOCKER", "false")
    override = "postgresql://custom_user:custom_pass@remote-host:5500/custom_db"
    monkeypatch.setenv("HOST_POSTGRES_DATABASE_URL", override)
    monkeypatch.setenv("HOST_POSTGRES_HOST", "ignored")
    monkeypatch.setenv("HOST_POSTGRES_PORT", "1234")

    original = "postgresql://rag_user:rag_password@postgres:5432/rag_db"
    resolved = _resolve_database_url_for_env(original)

    assert resolved == override
