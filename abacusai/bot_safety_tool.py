from .return_class import AbstractApiClass


class BotSafetyTool(AbstractApiClass):
    """
    A tool a personal agent's safety rule can name

    Args:
        client (ApiClient): An authenticated API Client instance
        target (str): What a rule on it stores as its target.
        label (str): The name people know it by.
        kind (str): APP (a service the agent connects to) or COMPUTER (the agent's browser, terminal and code, or the user's own computer through the desktop app).
    """

    def __init__(self, client, target=None, label=None, kind=None):
        super().__init__(client, None)
        self.target = target
        self.label = label
        self.kind = kind
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {f'target': repr(self.target), f'label': repr(self.label), f'kind': repr(self.kind)}
        class_name = "BotSafetyTool"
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
        resp = {'target': self.target, 'label': self.label, 'kind': self.kind}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
