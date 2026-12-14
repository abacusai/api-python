from .return_class import AbstractApiClass


class AudioListenerNotice(AbstractApiClass):
    """
    What became of a note a Listener session posts in its meeting's chat.

    Args:
        client (ApiClient): An authenticated API Client instance
        status (str): sent or not_sent.
        kind (str): Which note: start, pause or stop.
        reason (str): Why it was not sent: off, no_meeting, unsupported_app, not_now, meeting_changed, confirm (asks the user first), not_started (a pause or stop note before the start one was posted), superseded (a change older than the newest one asked about), not_connected, needs_permission, reconnect, app_off, meeting_not_found, not_in_chat or failed.
        channel (str): Where it went, or was tried (teams_chat); absent when no channel fits the meeting.
        message (str): The note itself, for the user to copy when it was not sent.
        atMs (int): When it was sent or tried.
        hold (bool): The organization requires this start note and it was not posted: the client keeps the session paused until it is (a resume asks again).
    """

    def __init__(self, client, status=None, kind=None, reason=None, channel=None, message=None, atMs=None, hold=None):
        super().__init__(client, None)
        self.status = status
        self.kind = kind
        self.reason = reason
        self.channel = channel
        self.message = message
        self.at_ms = atMs
        self.hold = hold
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'status': repr(self.status),
            f'kind': repr(self.kind),
            f'reason': repr(self.reason),
            f'channel': repr(self.channel),
            f'message': repr(self.message),
            f'at_ms': repr(self.at_ms),
            f'hold': repr(self.hold),
        }
        class_name = "AudioListenerNotice"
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
            'status': self.status,
            'kind': self.kind,
            'reason': self.reason,
            'channel': self.channel,
            'message': self.message,
            'at_ms': self.at_ms,
            'hold': self.hold,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
