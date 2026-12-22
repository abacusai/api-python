from .return_class import AbstractApiClass


class HomeWidgetRefresh(AbstractApiClass):
    """
    The answer to a Home Screen widget's refresh request (_refreshHomeWidget)

    Args:
        client (ApiClient): An authenticated API Client instance
        queued (bool): Whether a refresh run was queued.
        nextAllowedAt (str): When the next request can queue one, ISO 8601 UTC, or null (not live, or paused by the user).
    """

    def __init__(self, client, queued=None, nextAllowedAt=None):
        super().__init__(client, None)
        self.queued = queued
        self.next_allowed_at = nextAllowedAt
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {f'queued': repr(self.queued), f'next_allowed_at': repr(self.next_allowed_at)}
        class_name = "HomeWidgetRefresh"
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
        resp = {'queued': self.queued, 'next_allowed_at': self.next_allowed_at}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
