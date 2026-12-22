from .return_class import AbstractApiClass


class MediaProjectUndoState(AbstractApiClass):
    """
    Media Project Undo State — whether the chat's undo of one agent reply can still run.

    Args:
        client (ApiClient): An authenticated API Client instance
        mediaProjectId (id): The ID of the media project
        state (str): 'available' (the project still holds what the reply left), 'undone' (it is back where the reply started) or 'changed' (it has moved on since, so the undo would discard later work)
        changes (list): What the reply changed, oldest first; empty when the state is 'changed'
    """

    def __init__(self, client, mediaProjectId=None, state=None, changes=None):
        super().__init__(client, None)
        self.media_project_id = mediaProjectId
        self.state = state
        self.changes = changes
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'media_project_id': repr(self.media_project_id),
            f'state': repr(self.state),
            f'changes': repr(self.changes),
        }
        class_name = "MediaProjectUndoState"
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
        resp = {'media_project_id': self.media_project_id, 'state': self.state, 'changes': self.changes}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
