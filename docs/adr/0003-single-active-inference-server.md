# Enforce a single active Inference Server

Large local models such as 35B MoE checkpoints consume most of available workstation VRAM and RAM when loaded. We will enforce a single active Inference Server at a time in v1, stopping the running server and waiting for memory release before starting a different Model. This prevents out-of-memory failures without building a VRAM scheduler, with the trade-off that parallel requests targeting different Models serialize or trigger a model swap.
