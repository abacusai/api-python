from .return_class import AbstractApiClass


class BotRoomEvent(AbstractApiClass):
    """
    One line of a room: the person's message, an agent's reply, wait or pass, or an agent joining or leaving

    Args:
        client (ApiClient): An authenticated API Client instance
        messageIndex (int): Its position in the room.
        kind (str): message, reply, wait, pass, stopped, joined or left.
        text (str): The message or the reply; empty for a wait or a pass.
        createdAt (str): When it was written.
        botId (str): The agent it is from; absent on the person's message.
        name (str): That agent's name.
        to (list): The agents a message was sent to.
        forBotId (str): The agent a wait is for.
        lost (bool): On a pass, whether the agent's turn never started or was lost.
        deleted (bool): On a leave, whether the agent left because it was deleted.
    """

    def __init__(
        self,
        client,
        messageIndex=None,
        kind=None,
        text=None,
        createdAt=None,
        botId=None,
        name=None,
        to=None,
        forBotId=None,
        lost=None,
        deleted=None,
    ):
        super().__init__(client, None)
        self.message_index = messageIndex
        self.kind = kind
        self.text = text
        self.created_at = createdAt
        self.bot_id = botId
        self.name = name
        self.to = to
        self.for_bot_id = forBotId
        self.lost = lost
        self.deleted = deleted
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'message_index': repr(self.message_index),
            f'kind': repr(self.kind),
            f'text': repr(self.text),
            f'created_at': repr(self.created_at),
            f'bot_id': repr(self.bot_id),
            f'name': repr(self.name),
            f'to': repr(self.to),
            f'for_bot_id': repr(self.for_bot_id),
            f'lost': repr(self.lost),
            f'deleted': repr(self.deleted),
        }
        class_name = "BotRoomEvent"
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
            'message_index': self.message_index,
            'kind': self.kind,
            'text': self.text,
            'created_at': self.created_at,
            'bot_id': self.bot_id,
            'name': self.name,
            'to': self.to,
            'for_bot_id': self.for_bot_id,
            'lost': self.lost,
            'deleted': self.deleted,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
