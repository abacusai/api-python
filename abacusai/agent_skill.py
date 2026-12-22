from .return_class import AbstractApiClass


class AgentSkill(AbstractApiClass):
    """
    A skill that can be attached to an agent.

    Args:
        client (ApiClient): An authenticated API Client instance
        agentSkillId (str): The unique identifier of the skill.
        skillName (str): The name of the skill.
        description (str): A description of what the skill does.
        skillDirectoryName (str): The directory name where skill files are stored.
        chatllmProjectId (str): The project ID this skill is associated with.
        systemCreated (bool): Whether this skill was created by the system.
        enabled (bool): Whether the skill is currently enabled.
        default (bool): Whether this skill is a default skill.
        display (bool): Whether this skill should be displayed prominently in the dropdown.
        globalSkill (bool): Whether this skill is an organization-level global skill.
        owned (bool): Whether the skill's files live in the scope being listed, so the caller can edit them.
        createdAt (str): The timestamp when the skill was created.
        updatedAt (str): The timestamp when the skill was last updated.
        accessLevel (str): Sharing audience of an owned user skill: PRIVATE, USER_GROUPS (specific people or groups), or PUBLIC (anyone in the organization).
        sharedSkill (bool): Whether this skill is shared to the viewer by another user (use-only).
        sharedByEmail (str): Email of the user who shared this skill, on skills shared to the viewer.
        shareCount (int): Number of people an owned skill is shared with.
        shareGroupCount (int): Number of user groups an owned skill is shared with.
        sharedStoreDir (str): Directory name of the viewer's own copy of a shared skill, present once they opt in.
        hashedAgentSkillId (str): Hashed skill id used by skill share links.
        userDisabled (bool): Whether this system skill, or (in a project listing) this linked user skill, was explicitly disabled in the listed scope, keeping it listed instead of returning it to the import library.
        usedByTasks (bool): Whether any of the user's daemon tasks reference this skill, so disabling it will ask for confirmation.
        environments (list): The caller's "Use in" choice for this skill, ['cloud'] or ['local'], or null for auto (both).
        lastModifiedVia (str): Who last wrote the skill: web, device (published from a computer) or agent (the cloud agent's own skill tools); null before this was recorded.
        lastModifiedClient (str): The client label of that write, e.g. 'desktop 2.5.0 / Code', for a device publish.
        ownerName (str): In the admin's listing of members' skills, the name of the member who owns the skill, or of the project's creator for a project skill.
        ownerEmail (str): In the admin's listing of members' skills, that person's email.
        ownerRemoved (bool): In the admin's listing of members' skills, whether that person has left the organization.
        chatllmProjectName (str): In the admin's listing of members' skills, the name of the project a project skill belongs to.
        canDelete (bool): In the admin's listing of members' skills, whether this admin may delete the skill.
        canShare (bool): In the admin's listing of members' skills, whether this admin may change who the skill is shared with (for a project skill, the project's sharing).
        ownerUserId (str): In the admin's listing of members' skills, the hashed id of that owner or project creator.
        chatllmProjectDescription (str): In the admin's listing of members' skills, the description of the project a project skill belongs to.
        canTransfer (bool): In the admin's listing of members' skills, whether this admin may transfer the skill to another member.
        sourceLibraryKey (str): The Skills Library entry this skill was installed from, null for a skill the user made or imported themselves.
        displayName (str): The Skills Library's name for a skill that came from it (e.g. "PowerPoint Decks" for anthropic-pptx); absent otherwise.
        libraryKey (str): On a system skill the Skills Library lists, that entry's key; absent otherwise.
    """

    def __init__(
        self,
        client,
        agentSkillId=None,
        skillName=None,
        description=None,
        skillDirectoryName=None,
        chatllmProjectId=None,
        systemCreated=None,
        enabled=None,
        default=None,
        display=None,
        globalSkill=None,
        owned=None,
        createdAt=None,
        updatedAt=None,
        accessLevel=None,
        sharedSkill=None,
        sharedByEmail=None,
        shareCount=None,
        shareGroupCount=None,
        sharedStoreDir=None,
        hashedAgentSkillId=None,
        userDisabled=None,
        usedByTasks=None,
        environments=None,
        lastModifiedVia=None,
        lastModifiedClient=None,
        ownerName=None,
        ownerEmail=None,
        ownerRemoved=None,
        chatllmProjectName=None,
        canDelete=None,
        canShare=None,
        ownerUserId=None,
        chatllmProjectDescription=None,
        canTransfer=None,
        sourceLibraryKey=None,
        displayName=None,
        libraryKey=None,
    ):
        super().__init__(client, agentSkillId)
        self.agent_skill_id = agentSkillId
        self.skill_name = skillName
        self.description = description
        self.skill_directory_name = skillDirectoryName
        self.chatllm_project_id = chatllmProjectId
        self.system_created = systemCreated
        self.enabled = enabled
        self.default = default
        self.display = display
        self.global_skill = globalSkill
        self.owned = owned
        self.created_at = createdAt
        self.updated_at = updatedAt
        self.access_level = accessLevel
        self.shared_skill = sharedSkill
        self.shared_by_email = sharedByEmail
        self.share_count = shareCount
        self.share_group_count = shareGroupCount
        self.shared_store_dir = sharedStoreDir
        self.hashed_agent_skill_id = hashedAgentSkillId
        self.user_disabled = userDisabled
        self.used_by_tasks = usedByTasks
        self.environments = environments
        self.last_modified_via = lastModifiedVia
        self.last_modified_client = lastModifiedClient
        self.owner_name = ownerName
        self.owner_email = ownerEmail
        self.owner_removed = ownerRemoved
        self.chatllm_project_name = chatllmProjectName
        self.can_delete = canDelete
        self.can_share = canShare
        self.owner_user_id = ownerUserId
        self.chatllm_project_description = chatllmProjectDescription
        self.can_transfer = canTransfer
        self.source_library_key = sourceLibraryKey
        self.display_name = displayName
        self.library_key = libraryKey
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'agent_skill_id': repr(self.agent_skill_id),
            f'skill_name': repr(self.skill_name),
            f'description': repr(self.description),
            f'skill_directory_name': repr(self.skill_directory_name),
            f'chatllm_project_id': repr(self.chatllm_project_id),
            f'system_created': repr(self.system_created),
            f'enabled': repr(self.enabled),
            f'default': repr(self.default),
            f'display': repr(self.display),
            f'global_skill': repr(self.global_skill),
            f'owned': repr(self.owned),
            f'created_at': repr(self.created_at),
            f'updated_at': repr(self.updated_at),
            f'access_level': repr(self.access_level),
            f'shared_skill': repr(self.shared_skill),
            f'shared_by_email': repr(self.shared_by_email),
            f'share_count': repr(self.share_count),
            f'share_group_count': repr(self.share_group_count),
            f'shared_store_dir': repr(self.shared_store_dir),
            f'hashed_agent_skill_id': repr(self.hashed_agent_skill_id),
            f'user_disabled': repr(self.user_disabled),
            f'used_by_tasks': repr(self.used_by_tasks),
            f'environments': repr(self.environments),
            f'last_modified_via': repr(self.last_modified_via),
            f'last_modified_client': repr(self.last_modified_client),
            f'owner_name': repr(self.owner_name),
            f'owner_email': repr(self.owner_email),
            f'owner_removed': repr(self.owner_removed),
            f'chatllm_project_name': repr(self.chatllm_project_name),
            f'can_delete': repr(self.can_delete),
            f'can_share': repr(self.can_share),
            f'owner_user_id': repr(self.owner_user_id),
            f'chatllm_project_description': repr(self.chatllm_project_description),
            f'can_transfer': repr(self.can_transfer),
            f'source_library_key': repr(self.source_library_key),
            f'display_name': repr(self.display_name),
            f'library_key': repr(self.library_key),
        }
        class_name = "AgentSkill"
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
            'agent_skill_id': self.agent_skill_id,
            'skill_name': self.skill_name,
            'description': self.description,
            'skill_directory_name': self.skill_directory_name,
            'chatllm_project_id': self.chatllm_project_id,
            'system_created': self.system_created,
            'enabled': self.enabled,
            'default': self.default,
            'display': self.display,
            'global_skill': self.global_skill,
            'owned': self.owned,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'access_level': self.access_level,
            'shared_skill': self.shared_skill,
            'shared_by_email': self.shared_by_email,
            'share_count': self.share_count,
            'share_group_count': self.share_group_count,
            'shared_store_dir': self.shared_store_dir,
            'hashed_agent_skill_id': self.hashed_agent_skill_id,
            'user_disabled': self.user_disabled,
            'used_by_tasks': self.used_by_tasks,
            'environments': self.environments,
            'last_modified_via': self.last_modified_via,
            'last_modified_client': self.last_modified_client,
            'owner_name': self.owner_name,
            'owner_email': self.owner_email,
            'owner_removed': self.owner_removed,
            'chatllm_project_name': self.chatllm_project_name,
            'can_delete': self.can_delete,
            'can_share': self.can_share,
            'owner_user_id': self.owner_user_id,
            'chatllm_project_description': self.chatllm_project_description,
            'can_transfer': self.can_transfer,
            'source_library_key': self.source_library_key,
            'display_name': self.display_name,
            'library_key': self.library_key,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
