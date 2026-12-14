from .bot import Bot
from .return_class import AbstractApiClass


class BotChat(AbstractApiClass):
    """
    The caller's chat with a personal agent shared as an AI TeamMate (_openBotChat)

    Args:
        client (ApiClient): An authenticated API Client instance
        deploymentConversationId (str): The caller's conversation with the agent: the agent's own for its owner, the caller's private one for a team member.
        created (bool): Whether this call created the conversation (a team member's first open).
        bot (Bot): The agent as the caller sees it (as _describeBot).
    """

    def __init__(self, client, deploymentConversationId=None, created=None, bot={}):
        super().__init__(client, None)
        self.deployment_conversation_id = deploymentConversationId
        self.created = created
        self.bot = client._build_class(Bot, bot)
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'deployment_conversation_id': repr(self.deployment_conversation_id),
            f'created': repr(self.created),
            f'bot': repr(self.bot),
        }
        class_name = "BotChat"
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
            'deployment_conversation_id': self.deployment_conversation_id,
            'created': self.created,
            'bot': self._get_attribute_as_dict(self.bot),
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
