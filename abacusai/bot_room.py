from .bot_room_agent import BotRoomAgent
from .bot_room_event import BotRoomEvent
from .return_class import AbstractApiClass


class BotRoom(AbstractApiClass):
    """
    A group chat (room) with several of the caller's own personal agents

    Args:
        client (ApiClient): An authenticated API Client instance
        deploymentConversationId (str): The room's own conversation.
        name (str): The room's name.
        hasEarlier (bool): Whether the room has lines older than that page.
        agents (BotRoomAgent): The room's agents, in the order they joined.
        events (BotRoomEvent): A page of the room's lines, oldest first, when the room itself was asked for.
    """

    def __init__(self, client, deploymentConversationId=None, name=None, hasEarlier=None, agents={}, events={}):
        super().__init__(client, None)
        self.deployment_conversation_id = deploymentConversationId
        self.name = name
        self.has_earlier = hasEarlier
        self.agents = client._build_class(BotRoomAgent, agents)
        self.events = client._build_class(BotRoomEvent, events)
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'deployment_conversation_id': repr(self.deployment_conversation_id),
            f'name': repr(self.name),
            f'has_earlier': repr(self.has_earlier),
            f'agents': repr(self.agents),
            f'events': repr(self.events),
        }
        class_name = "BotRoom"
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
            'name': self.name,
            'has_earlier': self.has_earlier,
            'agents': self._get_attribute_as_dict(self.agents),
            'events': self._get_attribute_as_dict(self.events),
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
