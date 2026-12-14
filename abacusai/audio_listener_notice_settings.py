from .return_class import AbstractApiClass


class AudioListenerNoticeSettings(AbstractApiClass):
    """
    The notes a Listener session posts in its meeting's chat to tell the others when notes start being taken, pause and stop: the organization's setting, which its admins change.

    Args:
        client (ApiClient): An authenticated API Client instance
        enabled (bool): Whether the organization's sessions post any note. Off until an admin turns the notes on.
        required (bool): Whether a session in a meeting whose chat can be told stays paused until its start note is posted there. The note is then posted without asking the user first.
        notes (dict): Per note (start, which a resume posts again, pause and stop): whether it is posted (enabled) and its words (message).
        channels (dict): Per meeting app that can carry the notes (teams): the connector to connect (service), the scopes to ask it for (scopes) and whether the user's connection can post today (ready). Only when asked for.
        admin (dict): Only for an admin: the setting as stored, to change it. enabled (the notes at all), required (a session waits for its start note), notes (per note: its own switch enabled, its words message, '' for the default, and the default words default) and limit (the most characters a note may have).
    """

    def __init__(self, client, enabled=None, required=None, notes=None, channels=None, admin=None):
        super().__init__(client, None)
        self.enabled = enabled
        self.required = required
        self.notes = notes
        self.channels = channels
        self.admin = admin
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'enabled': repr(self.enabled),
            f'required': repr(self.required),
            f'notes': repr(self.notes),
            f'channels': repr(self.channels),
            f'admin': repr(self.admin),
        }
        class_name = "AudioListenerNoticeSettings"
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
            'enabled': self.enabled,
            'required': self.required,
            'notes': self.notes,
            'channels': self.channels,
            'admin': self.admin,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
