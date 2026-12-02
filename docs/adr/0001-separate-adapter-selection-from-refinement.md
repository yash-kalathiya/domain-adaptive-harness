# Separate adapter selection from automatic refinement

The first release will use hand-written, versioned domain adapters that the shared harness selects by task. Each adapter stays fixed during evaluation so the team can reproduce a result and attribute changes to a specific adapter version. Automatic refinement will follow once both domains have working pipelines and reliable evaluation that can judge proposed changes.
