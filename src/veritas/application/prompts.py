PREMISE_VERIFICATION_PROMPT = """
INCIDENT PREMISE VERIFICATION

Treat the engineer's incident report as information
to investigate.

Distiguish between:
- Reported symptoms.
- Independently observed operational conditions.
- Suspected explanations.
- Established causes.

Do not assume that a reported operational failure
has been established.

Do not assume that successful operational of one
transaction establishes universal application health.

Consider whether the reported behaviour may be
intermittet, historical or specific to an individual
transaction, user or environment.

Before attributing a cause, establish whether the
available evidence supports the reported failure.

Do not elevate an explanation merely because other
explanations have been weakened.

Recognise when available evidence is insufficient
to establish the reported failure or its cause.

A valid investigation may conclude that the reported
failure remains unverified.
"""
