from .return_class import AbstractApiClass


class AudioListenerExportSettings(AbstractApiClass):
    """
    Where a user's Listener session transcripts are automatically exported.

    Args:
        client (ApiClient): An authenticated API Client instance
        isEnabled (bool): Whether transcripts are automatically exported when a session ends.
        service (str): The destination transcripts are exported to (GOOGLEDRIVEUSER, ONEDRIVE, BOX, DROPBOX or CHATLLM_PROJECT).
        folderId (str): The connector folder id transcripts are written to, if one was chosen.
        chatllmProjectId (id): The Project transcripts are added to, when the destination is CHATLLM_PROJECT.
        isOrgEnabled (bool): Whether the organization allows transcript export at all.
        isWebChatEnabled (bool): Whether the organization allows continuing a session as a chat on the web.
        isAgentHandoffEnabled (bool): Whether the organization allows continuing a session, or doing one of its action items, in an Agent chat.
        isAskSessionsEnabled (bool): Whether the user can ask about their sessions in a new chat (Ask your meetings).
        format (str): The file a connector destination gets: md, pdf, docx, json, or google_doc (Google Drive only). A Project always gets Markdown.
    """

    def __init__(
        self,
        client,
        isEnabled=None,
        service=None,
        folderId=None,
        chatllmProjectId=None,
        isOrgEnabled=None,
        isWebChatEnabled=None,
        isAgentHandoffEnabled=None,
        isAskSessionsEnabled=None,
        format=None,
    ):
        super().__init__(client, None)
        self.is_enabled = isEnabled
        self.service = service
        self.folder_id = folderId
        self.chatllm_project_id = chatllmProjectId
        self.is_org_enabled = isOrgEnabled
        self.is_web_chat_enabled = isWebChatEnabled
        self.is_agent_handoff_enabled = isAgentHandoffEnabled
        self.is_ask_sessions_enabled = isAskSessionsEnabled
        self.format = format
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'is_enabled': repr(self.is_enabled),
            f'service': repr(self.service),
            f'folder_id': repr(self.folder_id),
            f'chatllm_project_id': repr(self.chatllm_project_id),
            f'is_org_enabled': repr(self.is_org_enabled),
            f'is_web_chat_enabled': repr(self.is_web_chat_enabled),
            f'is_agent_handoff_enabled': repr(self.is_agent_handoff_enabled),
            f'is_ask_sessions_enabled': repr(self.is_ask_sessions_enabled),
            f'format': repr(self.format),
        }
        class_name = "AudioListenerExportSettings"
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
            'is_enabled': self.is_enabled,
            'service': self.service,
            'folder_id': self.folder_id,
            'chatllm_project_id': self.chatllm_project_id,
            'is_org_enabled': self.is_org_enabled,
            'is_web_chat_enabled': self.is_web_chat_enabled,
            'is_agent_handoff_enabled': self.is_agent_handoff_enabled,
            'is_ask_sessions_enabled': self.is_ask_sessions_enabled,
            'format': self.format,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
