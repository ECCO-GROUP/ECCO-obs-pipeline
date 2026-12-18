"""
Native-grid MERRA2 sea level pressure, fetched and kept current by the pipeline.

The NASA-SSH inverse barometer (utils/processing_utils/merra2_ib.py) reads hourly SLP from
this store. It is not a dataset: nothing here is transformed or aggregated. It runs as the
``merra2`` step, before any dataset step, and records what it holds in Solr so dependent
transformations can tell how far MERRA2 reaches. See docs/adr/0004-merra2-native-store.md.
"""
