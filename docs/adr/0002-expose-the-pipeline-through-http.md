# Expose the evaluation pipeline through HTTP

The first end-to-end pipeline will expose HTTP endpoints for submitting parameters and accessing execution output. The API will be the interface to a containerized service and will give a future dashboard the same way to submit and inspect runs. The first release can therefore exercise the real integration boundary before the team builds a user interface.

Submitting an evaluation returns a run ID immediately. Clients use that ID to check status and retrieve saved results and traces, including after reconnecting. Start with one worker on Fedora and persist run records so they remain inspectable after a service restart.
