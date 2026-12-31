class ConversationError(Exception):
    """Base exception for conversation errors."""


class ConversationNotFoundError(ConversationError):
    """Raised when a conversation does not exist."""


class ConversationCapacityError(ConversationError):
    """Raised when the memory store is full."""

class ContextBudgetError(ConversationError):
    """Raised when the available context budget is exceeded."""