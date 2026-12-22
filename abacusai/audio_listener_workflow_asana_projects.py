from .return_class import AbstractApiClass


class AudioListenerWorkflowAsanaProjects(AbstractApiClass):
    """
    The Asana projects a workflow can put its tasks in.

    Args:
        client (ApiClient): An authenticated API Client instance
        connected (bool): Whether the user has connected Asana in ChatLLM's connectors.
        projects (list): Each project: gid, name, workspace_gid and workspace_name.
    """

    def __init__(self, client, connected=None, projects=None):
        super().__init__(client, None)
        self.connected = connected
        self.projects = projects
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {f'connected': repr(self.connected), f'projects': repr(self.projects)}
        class_name = "AudioListenerWorkflowAsanaProjects"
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
        resp = {'connected': self.connected, 'projects': self.projects}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
