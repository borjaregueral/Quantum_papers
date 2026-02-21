import asyncio
import logging
import pendulum

from .common import get_cached_services

logger = logging.getLogger(__name__)


async def run_paper_ingestion_pipeline(
    from_date: str,
    to_date: str,
    process_pdfs: bool = True,
) -> dict:
    """Async wrapper for the paper ingestion pipeline.

    :param from_date: Start date (YYYYMMDD) inclusive
    :param to_date: End date (YYYYMMDD) inclusive
    :param process_pdfs: Whether to download and process PDFs
    :returns: Dictionary with ingestion statistics
    """
    arxiv_client, _, database, metadata_fetcher, _ = get_cached_services()

    max_results = arxiv_client.max_results
    logger.info(f"Using default max_results from config: {max_results}")

    with database.get_session() as session:
        return await metadata_fetcher.fetch_and_process_papers(
            max_results=max_results,
            from_date=from_date,
            to_date=to_date,
            process_pdfs=process_pdfs,
            store_to_db=True,
            db_session=session,
        )


def fetch_daily_papers(**context):
    """Fetch recent papers from arXiv and store in PostgreSQL.

    This task:
    1. Determines the rolling window (defaults to last 3 months)
    2. Fetches papers from arXiv API for that range
    3. Downloads and processes PDFs using Docling
    4. Stores metadata and parsed content in PostgreSQL

    Note: OpenSearch indexing is handled by a separate dedicated task
    """
    logger.info("Starting daily paper fetching task")

    execution_date = context.get("execution_date")
    now_utc = execution_date or pendulum.now("UTC")
    to_dt = now_utc.subtract(days=1)
    from_dt = now_utc.subtract(months=12)

    from_date = from_dt.strftime("%Y%m%d")
    to_date = to_dt.strftime("%Y%m%d")

    logger.info(f"Fetching papers for window: {from_date} -> {to_date}")

    results = asyncio.run(
        run_paper_ingestion_pipeline(
            from_date=from_date,
            to_date=to_date,
            process_pdfs=True,
        )
    )

    logger.info(f"Fetch complete: {results['papers_fetched']} papers from {from_date} to {to_date}")

    results["from_date"] = from_date
    results["to_date"] = to_date
    ti = context.get("ti")
    if ti:
        ti.xcom_push(key="fetch_results", value=results)

    return results
