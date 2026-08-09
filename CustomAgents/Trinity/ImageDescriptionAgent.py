from CustomAgents.Trinity.ChatAgent import ChatAgent


class ImageDescriptionAgent(ChatAgent):
    """
    Runs once before ThoughtAgent. Sees the current message's image(s) and returns a factual,
    concise description used as the in-history anchor for the (separately-sent) blob.
    No Response Format in its YAML, so ChatAgent.parse_result takes the warning/bypass path and
    returns the raw text (same contract Generate relies on).
    """
    pass