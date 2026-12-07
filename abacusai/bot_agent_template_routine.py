from .return_class import AbstractApiClass


class BotAgentTemplateRoutine(AbstractApiClass):
    """
    A routine of a team agent that a template saved from it can carry

    Args:
        client (ApiClient): An authenticated API Client instance
        daemonTaskId (str): The id of the routine's scheduled task, to pick it when saving the template.
        name (str): The routine's name.
        prompt (str): What the routine runs.
        schedule (dict): When it runs (frequency cron, cron, timezone).
        paused (bool): Whether the routine is paused; the save dialog leaves it out unless picked.
    """

    def __init__(self, client, daemonTaskId=None, name=None, prompt=None, schedule=None, paused=None):
        super().__init__(client, None)
        self.daemon_task_id = daemonTaskId
        self.name = name
        self.prompt = prompt
        self.schedule = schedule
        self.paused = paused
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'daemon_task_id': repr(self.daemon_task_id),
            f'name': repr(self.name),
            f'prompt': repr(self.prompt),
            f'schedule': repr(self.schedule),
            f'paused': repr(self.paused),
        }
        class_name = "BotAgentTemplateRoutine"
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
            'daemon_task_id': self.daemon_task_id,
            'name': self.name,
            'prompt': self.prompt,
            'schedule': self.schedule,
            'paused': self.paused,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
