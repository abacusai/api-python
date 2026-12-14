from .return_class import AbstractApiClass


class HostedAppContainer(AbstractApiClass):
    """
    Deep agent app listing information.

    Args:
        client (ApiClient): An authenticated API Client instance
        deploymentConversationId (id): The deployment conversation ID
        name (str): The name of the app
        userId (id): The ID of the creation user
        email (str): The email of the creation user
        ownerRemoved (bool): The creation user left the organization (org admins only)
        createdAt (str): Creation timestamp
        updatedAt (str): Last update timestamp
        isDeployable (bool): Can this version be deployed
        deployedStatus (str): Deployment status (PENDING/ACTIVE/STOPPED/NOT_DEPLOYED)
        accessLevel (str): Access Level (PUBLIC/PRIVATE/DEDICATED/OWNER_ONLY)
        hostnames (list[dict]): Hostnames of the deployed app, each with its tag, access level, when it was last published and whether the caller may read its traffic analytics
        llmArtifactId (id): The ID of the LLM artifact
        artifactType (str): The type of the artifact
        deployedLlmArtifactId (id): The ID of the deployed LLM artifact
        hasDatabase (bool): Whether the app has a database associated to it
        hasStorage (bool): Whether the app has a cloud storage associated to it
        webAppProjectId (id): The ID of the web app project
        parentConversationId (id): The ID of the parent conversation
        appllmBranch (str): Git branch of the newest checkpoint when it was saved from a branch conversation
        branches (list[dict]): Open (not yet merged) branch conversations of the app, each with its conversation id, name, git branch, latest checkpoint, preview hostnames and owner
        projectMetadata (dict): The listing's slice of the web app project's metadata: api_documentation_path only
        memoryGb (float): The memory in GB of the web app deployment
        domainAliases (list): The domain aliases of the deployed app
        isThrottled (bool): Whether the app was stopped due to excessive resource usage
        scDeployedUrls (list): Live deployed URLs of a supercomputer conversation (tracked in conversation metadata)
        hasSupportAgent (bool): Whether this app has a support agent linked
        appAccessOnly (bool): The app is listed only because the caller can load a deployment of it, not through any of its conversations; its hostnames are then just the ones they can open, and the row carries only name, the three ids, artifact_type, the timestamps, hostnames (hostname, deployment_tag, access_level, can_view_analytics, published_at), deployed_status, access_level, is_throttled, project_metadata, app_access_only, can_edit, and developers and can_manage_developers (empty, false)
        canEdit (bool): Whether the caller passes the app's edit gate (rename, fork, memory, stop, deploy): owner, admin, editor, or a project/task/org-wide edit grant
        developers (list[dict]): The users ({user_id, name, email}) and user groups ({user_group_id, name}) holding EDIT on the app's first chat, its owner aside; empty unless the caller may manage that chat's sharing
        canManageDevelopers (bool): Whether the caller may change the developers (_setHostedAppDevelopers), by the chat share dialog's rule: the owner of the app's first chat or an admin who can open it
        versionCount (int): Number of saved versions (distinct checkpoints) of the app
        previewImageUrl (str): Screenshot of the newest checkpoint that captured one, for tiling the app in listings
    """

    def __init__(
        self,
        client,
        deploymentConversationId=None,
        name=None,
        userId=None,
        email=None,
        ownerRemoved=None,
        createdAt=None,
        updatedAt=None,
        isDeployable=None,
        deployedStatus=None,
        accessLevel=None,
        hostnames=None,
        llmArtifactId=None,
        artifactType=None,
        deployedLlmArtifactId=None,
        hasDatabase=None,
        hasStorage=None,
        webAppProjectId=None,
        parentConversationId=None,
        appllmBranch=None,
        branches=None,
        projectMetadata=None,
        memoryGb=None,
        domainAliases=None,
        isThrottled=None,
        scDeployedUrls=None,
        hasSupportAgent=None,
        appAccessOnly=None,
        canEdit=None,
        developers=None,
        canManageDevelopers=None,
        versionCount=None,
        previewImageUrl=None,
    ):
        super().__init__(client, None)
        self.deployment_conversation_id = deploymentConversationId
        self.name = name
        self.user_id = userId
        self.email = email
        self.owner_removed = ownerRemoved
        self.created_at = createdAt
        self.updated_at = updatedAt
        self.is_deployable = isDeployable
        self.deployed_status = deployedStatus
        self.access_level = accessLevel
        self.hostnames = hostnames
        self.llm_artifact_id = llmArtifactId
        self.artifact_type = artifactType
        self.deployed_llm_artifact_id = deployedLlmArtifactId
        self.has_database = hasDatabase
        self.has_storage = hasStorage
        self.web_app_project_id = webAppProjectId
        self.parent_conversation_id = parentConversationId
        self.appllm_branch = appllmBranch
        self.branches = branches
        self.project_metadata = projectMetadata
        self.memory_gb = memoryGb
        self.domain_aliases = domainAliases
        self.is_throttled = isThrottled
        self.sc_deployed_urls = scDeployedUrls
        self.has_support_agent = hasSupportAgent
        self.app_access_only = appAccessOnly
        self.can_edit = canEdit
        self.developers = developers
        self.can_manage_developers = canManageDevelopers
        self.version_count = versionCount
        self.preview_image_url = previewImageUrl
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'deployment_conversation_id': repr(self.deployment_conversation_id),
            f'name': repr(self.name),
            f'user_id': repr(self.user_id),
            f'email': repr(self.email),
            f'owner_removed': repr(self.owner_removed),
            f'created_at': repr(self.created_at),
            f'updated_at': repr(self.updated_at),
            f'is_deployable': repr(self.is_deployable),
            f'deployed_status': repr(self.deployed_status),
            f'access_level': repr(self.access_level),
            f'hostnames': repr(self.hostnames),
            f'llm_artifact_id': repr(self.llm_artifact_id),
            f'artifact_type': repr(self.artifact_type),
            f'deployed_llm_artifact_id': repr(self.deployed_llm_artifact_id),
            f'has_database': repr(self.has_database),
            f'has_storage': repr(self.has_storage),
            f'web_app_project_id': repr(self.web_app_project_id),
            f'parent_conversation_id': repr(self.parent_conversation_id),
            f'appllm_branch': repr(self.appllm_branch),
            f'branches': repr(self.branches),
            f'project_metadata': repr(self.project_metadata),
            f'memory_gb': repr(self.memory_gb),
            f'domain_aliases': repr(self.domain_aliases),
            f'is_throttled': repr(self.is_throttled),
            f'sc_deployed_urls': repr(self.sc_deployed_urls),
            f'has_support_agent': repr(self.has_support_agent),
            f'app_access_only': repr(self.app_access_only),
            f'can_edit': repr(self.can_edit),
            f'developers': repr(self.developers),
            f'can_manage_developers': repr(self.can_manage_developers),
            f'version_count': repr(self.version_count),
            f'preview_image_url': repr(self.preview_image_url),
        }
        class_name = "HostedAppContainer"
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
            'deployment_conversation_id': self.deployment_conversation_id,
            'name': self.name,
            'user_id': self.user_id,
            'email': self.email,
            'owner_removed': self.owner_removed,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'is_deployable': self.is_deployable,
            'deployed_status': self.deployed_status,
            'access_level': self.access_level,
            'hostnames': self.hostnames,
            'llm_artifact_id': self.llm_artifact_id,
            'artifact_type': self.artifact_type,
            'deployed_llm_artifact_id': self.deployed_llm_artifact_id,
            'has_database': self.has_database,
            'has_storage': self.has_storage,
            'web_app_project_id': self.web_app_project_id,
            'parent_conversation_id': self.parent_conversation_id,
            'appllm_branch': self.appllm_branch,
            'branches': self.branches,
            'project_metadata': self.project_metadata,
            'memory_gb': self.memory_gb,
            'domain_aliases': self.domain_aliases,
            'is_throttled': self.is_throttled,
            'sc_deployed_urls': self.sc_deployed_urls,
            'has_support_agent': self.has_support_agent,
            'app_access_only': self.app_access_only,
            'can_edit': self.can_edit,
            'developers': self.developers,
            'can_manage_developers': self.can_manage_developers,
            'version_count': self.version_count,
            'preview_image_url': self.preview_image_url,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
