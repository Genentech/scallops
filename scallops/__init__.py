import logging
import warnings

import anndata
import zarr

# registers scallops' anndata writers in place of anndata's
import scallops._anndata_io  # noqa: F401

from .experiment.elements import Experiment  # noqa: F401

warnings.filterwarnings(
    "ignore",
    # the message is matched with re.match, so each alternative has to match from the
    # start and must not have stray whitespace around the "|"
    message="Unclosed client.*|.*client_session.*|Unclosed connector.*",
    category=ResourceWarning,
)


def _drop_unclosed_aiohttp(record: logging.LogRecord) -> bool:
    # aiohttp's ClientSession/connector __del__ also reports unclosed sessions (e.g.
    # s3fs sessions left open at exit) via loop.call_exception_handler, which asyncio's
    # default handler logs as an error on the "asyncio" logger
    return not record.getMessage().startswith(
        ("Unclosed client session", "Unclosed connector")
    )


def _drop_shuffle_lifecycle(record: logging.LogRecord) -> bool:
    # distributed logs a warning every time a P2P shuffle (e.g. a rechunk) starts and
    # again when it is deactivated after finishing; keep the plugin's other warnings
    # (restarts, failed broadcasts), which flag real problems
    msg = record.getMessage()
    return not (
        msg.startswith("Shuffle ")
        and (" initialized by task " in msg or " deactivated due to stimulus " in msg)
    )


logging.getLogger("asyncio").addFilter(_drop_unclosed_aiohttp)
logging.getLogger("distributed.shuffle._scheduler_plugin").addFilter(
    _drop_shuffle_lifecycle
)
anndata.settings.auto_shard_zarr_v3 = False
zarr.config.set({"array.rectilinear_chunks": True})
