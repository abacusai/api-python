from .remote_control_conversation import RemoteControlConversation
from .return_class import AbstractApiClass


class RemoteControlConversationPage(AbstractApiClass):
    """
    One page of the conversations a user's desktops turned on for Remote Control.

    Args:
        client (ApiClient): An authenticated API Client instance
        nextCursor (str): Pass it as cursor for the next page; absent on the last page.
        conversations (RemoteControlConversation): The conversations on this page, most recently active first.
    """

    def __init__(self, client, nextCursor=None, conversations={}):
        super().__init__(client, None)
        self.next_cursor = nextCursor
        self.conversations = client._build_class(RemoteControlConversation, conversations)
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {f'next_cursor': repr(self.next_cursor), f'conversations': repr(self.conversations)}
        class_name = "RemoteControlConversationPage"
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
        resp = {'next_cursor': self.next_cursor, 'conversations': self._get_attribute_as_dict(self.conversations)}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
