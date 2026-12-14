from .return_class import AbstractApiClass


class BotRoomAgent(AbstractApiClass):
    """
    An agent in a room, with its conversation for that room

    Args:
        client (ApiClient): An authenticated API Client instance
        botId (str): The agent.
        name (str): The agent's name.
        lifecycle (str): The agent's lifecycle (ACTIVE or ARCHIVED).
        deploymentConversationId (str): The agent's room chat: its own conversation for this room.
        state (str): Where it stands on the latest message sent to it: WORKING, WAITING, PASSED, REPLIED, or empty before any.
        waitingForBotId (str): The agent it waits for, when WAITING.
        requestId (str): The request of its running turn, when WORKING and the turn has started: its stream is joined with it.
    """

    def __init__(
        self,
        client,
        botId=None,
        name=None,
        lifecycle=None,
        deploymentConversationId=None,
        state=None,
        waitingForBotId=None,
        requestId=None,
    ):
        super().__init__(client, None)
        self.bot_id = botId
        self.name = name
        self.lifecycle = lifecycle
        self.deployment_conversation_id = deploymentConversationId
        self.state = state
        self.waiting_for_bot_id = waitingForBotId
        self.request_id = requestId
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'bot_id': repr(self.bot_id),
            f'name': repr(self.name),
            f'lifecycle': repr(self.lifecycle),
            f'deployment_conversation_id': repr(self.deployment_conversation_id),
            f'state': repr(self.state),
            f'waiting_for_bot_id': repr(self.waiting_for_bot_id),
            f'request_id': repr(self.request_id),
        }
        class_name = "BotRoomAgent"
        repr_str = ',\n  '.join(
            [
                f'{key}={value}'
                for key, value in repr_dict.items()
                if getattr(self, key, None) is not None and key not in self.deprecated_keys
            ]
        )
        return f"{class_name}({repr_str})"

    def to_dict(self):
        """
        Get a dict representation of the parameters in this class

        Returns:
            dict: The dict value representation of the class parameters
        """
        resp = {
            'bot_id': self.bot_id,
            'name': self.name,
            'lifecycle': self.lifecycle,
            'deployment_conversation_id': self.deployment_conversation_id,
            'state': self.state,
            'waiting_for_bot_id': self.waiting_for_bot_id,
            'request_id': self.request_id,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
