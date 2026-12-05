# Route Agent Harnesses through an on-demand local proxy daemon

T3 Code reads model lists from its configured Agent Harnesses and cannot natively start or swap local Inference Servers when a user picks a different Model. We will run a local OpenAI-compatible proxy daemon on one fixed loopback port, point Agent Harnesses at it, and start or swap the target Inference Server on demand when requests arrive. This makes model switching seamless from inside T3 Code, at the cost of maintaining an HTTP and SSE proxy with request locking and readiness checks instead of a stateless config generator.
