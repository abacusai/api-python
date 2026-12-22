from .return_class import AbstractApiClass


class AudioListenerWorkflowFolder(AbstractApiClass):
    """
    The SharePoint or OneDrive folder a workflow's pasted link opens.

    Args:
        client (ApiClient): An authenticated API Client instance
        folderName (str): The folder's name.
        webUrl (str): The folder's address in the browser.
    """

    def __init__(self, client, folderName=None, webUrl=None):
        super().__init__(client, None)
        self.folder_name = folderName
        self.web_url = webUrl
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {f'folder_name': repr(self.folder_name), f'web_url': repr(self.web_url)}
        class_name = "AudioListenerWorkflowFolder"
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
        resp = {'folder_name': self.folder_name, 'web_url': self.web_url}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
