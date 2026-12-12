# Security policy

Report suspected vulnerabilities or exposed credentials through [GitHub private
vulnerability reporting](https://github.com/Robemio/CAST/security/advisories/new)
when available. If GitHub does not offer private reporting, use a private
contact channel with the maintainers. Keep sensitive details out of public
issues and pull requests.

Include the affected commit, the command or stage involved, and the impact.
Remove credentials, private paths, and sensitive data from any logs you share.

CAST is a local research pipeline. Use trusted datasets, cached generation
outputs, calibration artifacts, and checkpoints. The training and inference
tools load PyTorch files with pickle enabled, and the calibration scorer
interprets input strings with SymPy.
