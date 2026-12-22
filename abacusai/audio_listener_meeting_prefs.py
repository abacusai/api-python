from .return_class import AbstractApiClass


class AudioListenerMeetingPrefs(AbstractApiClass):
    """
    The user's meeting preferences for the Listener.

    Args:
        client (ApiClient): An authenticated API Client instance
        bot (dict): Whether the notetaker can be sent to meetings (available), why not (reason: not_enabled or paid_plan), the meeting apps it joins (platforms) and its Google account (bot_email).
        botDefault (str): Who takes the notes of a meeting by default: local (this computer) or bot (the notetaker).
        announce (bool): Whether the user's sessions tell the meeting's chat that notes are being taken. The organization's setting wins when it is on.
        orgAnnounce (dict): The organization's meeting-note setting: enabled, and required (a session waits for its start note).
    """

    def __init__(self, client, bot=None, botDefault=None, announce=None, orgAnnounce=None):
        super().__init__(client, None)
        self.bot = bot
        self.bot_default = botDefault
        self.announce = announce
        self.org_announce = orgAnnounce
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'bot': repr(self.bot),
            f'bot_default': repr(self.bot_default),
            f'announce': repr(self.announce),
            f'org_announce': repr(self.org_announce),
        }
        class_name = "AudioListenerMeetingPrefs"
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
            'bot': self.bot,
            'bot_default': self.bot_default,
            'announce': self.announce,
            'org_announce': self.org_announce,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
