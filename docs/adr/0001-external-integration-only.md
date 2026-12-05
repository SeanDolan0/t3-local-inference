# Integrate through T3 Code external extension points only

T3 Code ships as a packaged binary and updates independently of this project. We will integrate exclusively through T3 Code's external configuration and protocol surfaces, namely `settings.json`, `acpRegistry`, harness config files, and MCP, rather than patching or forking T3 Code. This keeps the integration resilient across T3 Code upgrades, at the cost of working within T3 Code's existing provider capabilities and UI behavior.
