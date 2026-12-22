from .return_class import AbstractApiClass


class AudioListenerWorkflows(AbstractApiClass):
    """
    What the user wants done with a Listener session once it ends (cluster_proxy/audio_listener_workflows.py).

    Args:
        client (ApiClient): An authenticated API Client instance
        workflows (list): Each workflow: id, is_enabled, action (email_summary, google_doc, save_file or asana_tasks), filter (template_ids: the templates it applies to, none for all) and config (email: to_self, recipients, send_from, to_invitees, include_links, include; Doc: folder_id, folder_name, include; file: folder_url, folder_name, file_format, include; Asana: workspace_gid, workspace_name, project_gid, project_name, assign).
        isOrgEnabled (bool): Whether the organization allows workflows at all.
        actions (list): The actions a workflow can have.
    """

    def __init__(self, client, workflows=None, isOrgEnabled=None, actions=None):
        super().__init__(client, None)
        self.workflows = workflows
        self.is_org_enabled = isOrgEnabled
        self.actions = actions
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'workflows': repr(self.workflows),
            f'is_org_enabled': repr(self.is_org_enabled),
            f'actions': repr(self.actions),
        }
        class_name = "AudioListenerWorkflows"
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
        resp = {'workflows': self.workflows, 'is_org_enabled': self.is_org_enabled, 'actions': self.actions}
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
