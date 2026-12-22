from .deployment_conversation_event import DeploymentConversationEvent
from .hosted_artifact import HostedArtifact
from .mobile_build_info import MobileBuildInfo
from .return_class import AbstractApiClass


class DeploymentConversation(AbstractApiClass):
    """
    A deployment conversation.

    Args:
        client (ApiClient): An authenticated API Client instance
        deploymentConversationId (str): The unique identifier of the deployment conversation.
        name (str): The name of the deployment conversation.
        deploymentId (str): The deployment id associated with the deployment conversation.
        ownerUserId (str): The user id of the owner of the deployment conversation.
        ownerOrgId (str): The organization id of the owner of the deployment conversation.
        createdAt (str): The timestamp at which the deployment conversation was created.
        lastEventCreatedAt (str): The timestamp at which the most recent corresponding deployment conversation event was created at.
        hasHistory (bool): Whether the deployment conversation has any history.
        externalSessionId (str): The external session id associated with the deployment conversation.
        regenerateAttempt (int): The sequence number of regeneration. Not regenerated if 0.
        externalApplicationId (str): The external application id associated with the deployment conversation.
        unusedDocumentUploadIds (list[str]): The list of unused document upload ids associated with the deployment conversation.
        humanizeInstructions (dict): Instructions for humanizing the conversation.
        conversationWarning (str): Extra text associated with the deployment conversation (to show it at the bottom of chatbot).
        conversationType (str): The type of the conversation, which depicts the application it caters to.
        metadata (dict): Additional backend information about the conversation.
        hasAppCheckpoints (bool): Whether the conversation may have saved app checkpoints (web app, web server, or mobile app versions, or it ran on the SuperComputer, whose project checkpoints are recorded per-path) — i.e. deleting it can destroy app versions. Set on list responses.
        predictionOverrides (dict): Per-conversation prediction overrides; carries the last-used virtual ChatLLM model's llm_name so the picker/URL can restore it on reopen.
        llmDisplayName (str): The display name of the LLM model used to generate the most recent response. Only used for system-created bots.
        llmBotIcon (str): The icon location of the LLM model used to generate the most recent response. Only used for system-created bots.
        searchSuggestions (list): The list of search suggestions for the conversation.
        chatllmTaskId (str): The chatllm task id associated with the deployment conversation.
        chatllmProjectId (str): The chatllm project id associated with the deployment conversation.
        chatllmProjectAccessible (bool): Whether the viewer may open the associated project; false for a conversation shared directly with a viewer who is not part of its project.
        verticalType (str): For Expert (vertical) conversations, the owning vertical's type (HEALTH / ROLE_PLAY / LEGAL); null for regular conversations. Lets the unified list mark Expert convos and pick their icon.
        conversationStatus (str): The status of the deployment conversation (used for deep agent conversations).
        computerStatus (str): The status of the computer associated with the deployment conversation (used for deep agent conversations).
        filesystemStatus (str): The status of the filesystem associated with the deployment conversation (used for deep agent conversations).
        totalEvents (int): The total number of events in the deployment conversation.
        ancestorTotalEvents (int): Events in the conversations this one was forked from, summed up the parent chain; set on forked agent conversations.
        firstVisibleEventIndex (int): The conversation_sequence_number of the first visible event, for FE pagination boundary.
        contestNames (list[str]): Names of contests that this deployment is a part of.
        daemonTaskId (str): The daemon task id associated with the deployment conversation.
        sourceDaemonTaskId (str): The daemon task created from this conversation (latest with a hosted database when several were), set on task source conversations.
        daemonTaskRunNumber (int): The 1-based run number of this conversation within its daemon task, set only for conversations holding a single run.
        botDeleted (bool): Whether the agent (bot) whose scheduled task ran in this conversation has since been deleted; set only on such run conversations.
        parentDeploymentConversationId (str): The parent deployment conversation id associated with the deployment conversation.
        sourceDeploymentConversationId (str): The conversation this one was forked from; also set for parallel/workspace copies, which have no parent conversation.
        sourceDeploymentConversationName (str): The name of the conversation this one was forked from.
        isParallelFork (bool): Whether this conversation was forked to run alongside its source ("work in parallel").
        sharedHomeDirectory (bool): Whether this conversation is part of a shared-home-directory group — true if it has a parent conversation or at least one child conversation.
        introMessage (str): The intro message for the deployment conversation.
        introMessagePending (bool): Whether a forked conversation's intro message is still being written; re-read the conversation until it is false.
        previewInfo (dict): App preview info.
        latestContext (dict): dict containing a list of important segments for pagination in deepagent.
        shareType (str): The sharing status of the deployment conversation (PUBLIC or PRIVATE).
        isShared (bool): Whether the owner has an active share on the conversation (org/public tier or any person/group grant). Set on list responses.
        isArchived (bool): Whether the owner archived the conversation (hidden from the default lists).
        pushNotificationsEnabled (bool): Whether push notifications are enabled for the deployment conversation.
        platform (str): The platform the conversation was created from (WEB, IOS, ANDROID).
        agentType (str): The type of agent for the deployment conversation (e.g., MASTER_AGENT).
        agentLifecycle (str): The lifecycle state of the agent (PENDING, STOPPED, COMPLETED).
        orchestratorDeploymentConversationId (str): The deployment conversation id of the orchestrating master agent, if this conversation is a worker in an agent swarm.
        projectCreditsUsed (int): The total credits used by all the conversations in the project.
        webAppProjectId (str): The web app project id associated with the deployment conversation, if any.
        personalAgentComputerId (str): For SuperComputer conversations, the personal agent computer (VM) this conversation is pinned to, if any.
        scDeployedUrls (list): For SuperComputer conversations, the deployed URLs across the conversation's shared-home family (derived at read time; entries carry url and recorded_at).
        roleplayCharacter (dict): For Role Play conversations, the minimal character display (name and image) attached so a viewer who does not own the private character can still see who they're chatting with.
        loopType (str): For Media Studio conversations, the dedicated agentic loop the conversation is pinned to (e.g. ad_creation); null when unpinned or not Media Studio.
        hasOpenArtifactComments (bool): Whether the conversation has a live unresolved artifact comment thread, i.e. one that can be handed to Abacus and come back as a server-started turn. Set only for SuperAgent conversations in orgs with artifact_comment_collaboration.
        pendingTriggerType (str): Set while the conversation is paused waiting for a scheduled resume (e.g. TIMED); null once resumed.
        nextTriggerCheckTime (str): When the scheduler will next resume the paused conversation; null when not paused.
        chatShared (bool): Whether this viewer may read the chat of a Listener session (false when its owner shares the session without the chat).
        threadRuns (list): For a shared agent chat with threads, the thread turns in flight (thread_root_seq, request_id, user_name, started_at, is_own: the caller's own message's turn); absent otherwise.
        threadMarks (list): For a shared agent chat with threads, the caller's own marks on the threads they asked a delegated task for work in (thread_root_seq, seen_seq, dismissed_seq); absent otherwise.
        history (DeploymentConversationEvent): The history of the deployment conversation.
        hostedArtifacts (HostedArtifact): Artifacts that have been deployed by this conversation.
        mobileBuildInfo (MobileBuildInfo): List of mobile app builds with type, build URL, status, and IDs.
    """

    def __init__(
        self,
        client,
        deploymentConversationId=None,
        name=None,
        deploymentId=None,
        ownerUserId=None,
        ownerOrgId=None,
        createdAt=None,
        lastEventCreatedAt=None,
        hasHistory=None,
        externalSessionId=None,
        regenerateAttempt=None,
        externalApplicationId=None,
        unusedDocumentUploadIds=None,
        humanizeInstructions=None,
        conversationWarning=None,
        conversationType=None,
        metadata=None,
        hasAppCheckpoints=None,
        predictionOverrides=None,
        llmDisplayName=None,
        llmBotIcon=None,
        searchSuggestions=None,
        chatllmTaskId=None,
        chatllmProjectId=None,
        chatllmProjectAccessible=None,
        verticalType=None,
        conversationStatus=None,
        computerStatus=None,
        filesystemStatus=None,
        totalEvents=None,
        ancestorTotalEvents=None,
        firstVisibleEventIndex=None,
        contestNames=None,
        daemonTaskId=None,
        sourceDaemonTaskId=None,
        daemonTaskRunNumber=None,
        botDeleted=None,
        parentDeploymentConversationId=None,
        sourceDeploymentConversationId=None,
        sourceDeploymentConversationName=None,
        isParallelFork=None,
        sharedHomeDirectory=None,
        introMessage=None,
        introMessagePending=None,
        previewInfo=None,
        latestContext=None,
        shareType=None,
        isShared=None,
        isArchived=None,
        pushNotificationsEnabled=None,
        platform=None,
        agentType=None,
        agentLifecycle=None,
        orchestratorDeploymentConversationId=None,
        projectCreditsUsed=None,
        webAppProjectId=None,
        personalAgentComputerId=None,
        scDeployedUrls=None,
        roleplayCharacter=None,
        loopType=None,
        hasOpenArtifactComments=None,
        pendingTriggerType=None,
        nextTriggerCheckTime=None,
        chatShared=None,
        threadRuns=None,
        threadMarks=None,
        history={},
        hostedArtifacts={},
        mobileBuildInfo={},
    ):
        super().__init__(client, deploymentConversationId)
        self.deployment_conversation_id = deploymentConversationId
        self.name = name
        self.deployment_id = deploymentId
        self.owner_user_id = ownerUserId
        self.owner_org_id = ownerOrgId
        self.created_at = createdAt
        self.last_event_created_at = lastEventCreatedAt
        self.has_history = hasHistory
        self.external_session_id = externalSessionId
        self.regenerate_attempt = regenerateAttempt
        self.external_application_id = externalApplicationId
        self.unused_document_upload_ids = unusedDocumentUploadIds
        self.humanize_instructions = humanizeInstructions
        self.conversation_warning = conversationWarning
        self.conversation_type = conversationType
        self.metadata = metadata
        self.has_app_checkpoints = hasAppCheckpoints
        self.prediction_overrides = predictionOverrides
        self.llm_display_name = llmDisplayName
        self.llm_bot_icon = llmBotIcon
        self.search_suggestions = searchSuggestions
        self.chatllm_task_id = chatllmTaskId
        self.chatllm_project_id = chatllmProjectId
        self.chatllm_project_accessible = chatllmProjectAccessible
        self.vertical_type = verticalType
        self.conversation_status = conversationStatus
        self.computer_status = computerStatus
        self.filesystem_status = filesystemStatus
        self.total_events = totalEvents
        self.ancestor_total_events = ancestorTotalEvents
        self.first_visible_event_index = firstVisibleEventIndex
        self.contest_names = contestNames
        self.daemon_task_id = daemonTaskId
        self.source_daemon_task_id = sourceDaemonTaskId
        self.daemon_task_run_number = daemonTaskRunNumber
        self.bot_deleted = botDeleted
        self.parent_deployment_conversation_id = parentDeploymentConversationId
        self.source_deployment_conversation_id = sourceDeploymentConversationId
        self.source_deployment_conversation_name = sourceDeploymentConversationName
        self.is_parallel_fork = isParallelFork
        self.shared_home_directory = sharedHomeDirectory
        self.intro_message = introMessage
        self.intro_message_pending = introMessagePending
        self.preview_info = previewInfo
        self.latest_context = latestContext
        self.share_type = shareType
        self.is_shared = isShared
        self.is_archived = isArchived
        self.push_notifications_enabled = pushNotificationsEnabled
        self.platform = platform
        self.agent_type = agentType
        self.agent_lifecycle = agentLifecycle
        self.orchestrator_deployment_conversation_id = orchestratorDeploymentConversationId
        self.project_credits_used = projectCreditsUsed
        self.web_app_project_id = webAppProjectId
        self.personal_agent_computer_id = personalAgentComputerId
        self.sc_deployed_urls = scDeployedUrls
        self.roleplay_character = roleplayCharacter
        self.loop_type = loopType
        self.has_open_artifact_comments = hasOpenArtifactComments
        self.pending_trigger_type = pendingTriggerType
        self.next_trigger_check_time = nextTriggerCheckTime
        self.chat_shared = chatShared
        self.thread_runs = threadRuns
        self.thread_marks = threadMarks
        self.history = client._build_class(DeploymentConversationEvent, history)
        self.hosted_artifacts = client._build_class(HostedArtifact, hostedArtifacts)
        self.mobile_build_info = client._build_class(MobileBuildInfo, mobileBuildInfo)
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'deployment_conversation_id': repr(self.deployment_conversation_id),
            f'name': repr(self.name),
            f'deployment_id': repr(self.deployment_id),
            f'owner_user_id': repr(self.owner_user_id),
            f'owner_org_id': repr(self.owner_org_id),
            f'created_at': repr(self.created_at),
            f'last_event_created_at': repr(self.last_event_created_at),
            f'has_history': repr(self.has_history),
            f'external_session_id': repr(self.external_session_id),
            f'regenerate_attempt': repr(self.regenerate_attempt),
            f'external_application_id': repr(self.external_application_id),
            f'unused_document_upload_ids': repr(self.unused_document_upload_ids),
            f'humanize_instructions': repr(self.humanize_instructions),
            f'conversation_warning': repr(self.conversation_warning),
            f'conversation_type': repr(self.conversation_type),
            f'metadata': repr(self.metadata),
            f'has_app_checkpoints': repr(self.has_app_checkpoints),
            f'prediction_overrides': repr(self.prediction_overrides),
            f'llm_display_name': repr(self.llm_display_name),
            f'llm_bot_icon': repr(self.llm_bot_icon),
            f'search_suggestions': repr(self.search_suggestions),
            f'chatllm_task_id': repr(self.chatllm_task_id),
            f'chatllm_project_id': repr(self.chatllm_project_id),
            f'chatllm_project_accessible': repr(self.chatllm_project_accessible),
            f'vertical_type': repr(self.vertical_type),
            f'conversation_status': repr(self.conversation_status),
            f'computer_status': repr(self.computer_status),
            f'filesystem_status': repr(self.filesystem_status),
            f'total_events': repr(self.total_events),
            f'ancestor_total_events': repr(self.ancestor_total_events),
            f'first_visible_event_index': repr(self.first_visible_event_index),
            f'contest_names': repr(self.contest_names),
            f'daemon_task_id': repr(self.daemon_task_id),
            f'source_daemon_task_id': repr(self.source_daemon_task_id),
            f'daemon_task_run_number': repr(self.daemon_task_run_number),
            f'bot_deleted': repr(self.bot_deleted),
            f'parent_deployment_conversation_id': repr(self.parent_deployment_conversation_id),
            f'source_deployment_conversation_id': repr(self.source_deployment_conversation_id),
            f'source_deployment_conversation_name': repr(self.source_deployment_conversation_name),
            f'is_parallel_fork': repr(self.is_parallel_fork),
            f'shared_home_directory': repr(self.shared_home_directory),
            f'intro_message': repr(self.intro_message),
            f'intro_message_pending': repr(self.intro_message_pending),
            f'preview_info': repr(self.preview_info),
            f'latest_context': repr(self.latest_context),
            f'share_type': repr(self.share_type),
            f'is_shared': repr(self.is_shared),
            f'is_archived': repr(self.is_archived),
            f'push_notifications_enabled': repr(self.push_notifications_enabled),
            f'platform': repr(self.platform),
            f'agent_type': repr(self.agent_type),
            f'agent_lifecycle': repr(self.agent_lifecycle),
            f'orchestrator_deployment_conversation_id': repr(self.orchestrator_deployment_conversation_id),
            f'project_credits_used': repr(self.project_credits_used),
            f'web_app_project_id': repr(self.web_app_project_id),
            f'personal_agent_computer_id': repr(self.personal_agent_computer_id),
            f'sc_deployed_urls': repr(self.sc_deployed_urls),
            f'roleplay_character': repr(self.roleplay_character),
            f'loop_type': repr(self.loop_type),
            f'has_open_artifact_comments': repr(self.has_open_artifact_comments),
            f'pending_trigger_type': repr(self.pending_trigger_type),
            f'next_trigger_check_time': repr(self.next_trigger_check_time),
            f'chat_shared': repr(self.chat_shared),
            f'thread_runs': repr(self.thread_runs),
            f'thread_marks': repr(self.thread_marks),
            f'history': repr(self.history),
            f'hosted_artifacts': repr(self.hosted_artifacts),
            f'mobile_build_info': repr(self.mobile_build_info),
        }
        class_name = "DeploymentConversation"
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
            'deployment_id': self.deployment_id,
            'owner_user_id': self.owner_user_id,
            'owner_org_id': self.owner_org_id,
            'created_at': self.created_at,
            'last_event_created_at': self.last_event_created_at,
            'has_history': self.has_history,
            'external_session_id': self.external_session_id,
            'regenerate_attempt': self.regenerate_attempt,
            'external_application_id': self.external_application_id,
            'unused_document_upload_ids': self.unused_document_upload_ids,
            'humanize_instructions': self.humanize_instructions,
            'conversation_warning': self.conversation_warning,
            'conversation_type': self.conversation_type,
            'metadata': self.metadata,
            'has_app_checkpoints': self.has_app_checkpoints,
            'prediction_overrides': self.prediction_overrides,
            'llm_display_name': self.llm_display_name,
            'llm_bot_icon': self.llm_bot_icon,
            'search_suggestions': self.search_suggestions,
            'chatllm_task_id': self.chatllm_task_id,
            'chatllm_project_id': self.chatllm_project_id,
            'chatllm_project_accessible': self.chatllm_project_accessible,
            'vertical_type': self.vertical_type,
            'conversation_status': self.conversation_status,
            'computer_status': self.computer_status,
            'filesystem_status': self.filesystem_status,
            'total_events': self.total_events,
            'ancestor_total_events': self.ancestor_total_events,
            'first_visible_event_index': self.first_visible_event_index,
            'contest_names': self.contest_names,
            'daemon_task_id': self.daemon_task_id,
            'source_daemon_task_id': self.source_daemon_task_id,
            'daemon_task_run_number': self.daemon_task_run_number,
            'bot_deleted': self.bot_deleted,
            'parent_deployment_conversation_id': self.parent_deployment_conversation_id,
            'source_deployment_conversation_id': self.source_deployment_conversation_id,
            'source_deployment_conversation_name': self.source_deployment_conversation_name,
            'is_parallel_fork': self.is_parallel_fork,
            'shared_home_directory': self.shared_home_directory,
            'intro_message': self.intro_message,
            'intro_message_pending': self.intro_message_pending,
            'preview_info': self.preview_info,
            'latest_context': self.latest_context,
            'share_type': self.share_type,
            'is_shared': self.is_shared,
            'is_archived': self.is_archived,
            'push_notifications_enabled': self.push_notifications_enabled,
            'platform': self.platform,
            'agent_type': self.agent_type,
            'agent_lifecycle': self.agent_lifecycle,
            'orchestrator_deployment_conversation_id': self.orchestrator_deployment_conversation_id,
            'project_credits_used': self.project_credits_used,
            'web_app_project_id': self.web_app_project_id,
            'personal_agent_computer_id': self.personal_agent_computer_id,
            'sc_deployed_urls': self.sc_deployed_urls,
            'roleplay_character': self.roleplay_character,
            'loop_type': self.loop_type,
            'has_open_artifact_comments': self.has_open_artifact_comments,
            'pending_trigger_type': self.pending_trigger_type,
            'next_trigger_check_time': self.next_trigger_check_time,
            'chat_shared': self.chat_shared,
            'thread_runs': self.thread_runs,
            'thread_marks': self.thread_marks,
            'history': self._get_attribute_as_dict(self.history),
            'hosted_artifacts': self._get_attribute_as_dict(self.hosted_artifacts),
            'mobile_build_info': self._get_attribute_as_dict(self.mobile_build_info),
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}

    def get_org_connector_auth(self):
        """
        Returns org-level connector auth bound to a deployment conversation. Currently

        supports Slack only: the org bot token for a SLACK_TAG conversation.


        Args:
            deployment_conversation_id (str): The SLACK_TAG deployment conversation id used to resolve Slack context.

        Returns:
            UnifiedConnector: The org-level connector with the authentication details.
        """
        return self.client.get_org_connector_auth(self.deployment_conversation_id)

    def get(
        self,
        external_session_id: str = None,
        deployment_id: str = None,
        filter_intermediate_conversation_events: bool = True,
        get_unused_document_uploads: bool = False,
        start: int = None,
        limit: int = None,
        include_all_versions: bool = False,
    ):
        """
        Gets a deployment conversation.

        Args:
            external_session_id (str): External session ID of the conversation.
            deployment_id (str): The deployment this conversation belongs to. This is required if not logged in.
            filter_intermediate_conversation_events (bool): If true, intermediate conversation events will be filtered out. Default is true.
            get_unused_document_uploads (bool): If true, unused document uploads will be returned. Default is false.
            start (int): The start index of the conversation.
            limit (int): The limit of the conversation.
            include_all_versions (bool): If True, includes all versions of the last bot message for version switching functionality.

        Returns:
            DeploymentConversation: The deployment conversation.
        """
        return self.client.get_deployment_conversation(
            self.deployment_conversation_id,
            external_session_id,
            deployment_id,
            filter_intermediate_conversation_events,
            get_unused_document_uploads,
            start,
            limit,
            include_all_versions,
        )

    def get_event_segments(self, conversation_sequence_number: int):
        """
        Gets the full segments of one event of a deployment conversation, for a turn that get_deployment_conversation trimmed.

        Args:
            conversation_sequence_number (int): The sequence number (message index) of the event.

        Returns:
            DeploymentConversationEvent: The conversation event with its full, untrimmed segments.
        """
        return self.client.get_deployment_conversation_event_segments(
            self.deployment_conversation_id, conversation_sequence_number
        )

    def get_file(self, file_path: str):
        """
        Gets a deployment conversation file.

        Args:
            file_path (str): The path of the file to get.
        """
        return self.client.get_deployment_conversation_file(self.deployment_conversation_id, file_path)

    def delete(self, deployment_id: str = None):
        """
        Delete a Deployment Conversation.

        Args:
            deployment_id (str): The deployment this conversation belongs to. This is required if not logged in.
        """
        return self.client.delete_deployment_conversation(self.deployment_conversation_id, deployment_id)

    def clear(self, external_session_id: str = None, deployment_id: str = None, user_message_indices: list = None):
        """
        Clear the message history of a Deployment Conversation.

        Args:
            external_session_id (str): The external session id associated with the deployment conversation.
            deployment_id (str): The deployment this conversation belongs to. This is required if not logged in.
            user_message_indices (list): Optional list of user message indices to clear. The associated bot response will also be cleared. If not provided, all messages will be cleared.
        """
        return self.client.clear_deployment_conversation(
            self.deployment_conversation_id, external_session_id, deployment_id, user_message_indices
        )

    def set_feedback(
        self,
        message_index: int,
        is_useful: bool = None,
        is_not_useful: bool = None,
        feedback: str = None,
        feedback_type: str = None,
        deployment_id: str = None,
    ):
        """
        Sets a deployment conversation message as useful or not useful

        Args:
            message_index (int): The index of the deployment conversation message
            is_useful (bool): If the message is useful. If true, the message is useful. If false, clear the useful flag.
            is_not_useful (bool): If the message is not useful. If true, the message is not useful. If set to false, clear the useful flag.
            feedback (str): Optional feedback on why the message is useful or not useful
            feedback_type (str): Optional feedback type
            deployment_id (str): The deployment this conversation belongs to. This is required if not logged in.
        """
        return self.client.set_deployment_conversation_feedback(
            self.deployment_conversation_id, message_index, is_useful, is_not_useful, feedback, feedback_type, deployment_id
        )

    def rename(self, name: str, deployment_id: str = None):
        """
        Rename a Deployment Conversation.

        Args:
            name (str): The new name of the conversation.
            deployment_id (str): The deployment this conversation belongs to. This is required if not logged in.
        """
        return self.client.rename_deployment_conversation(self.deployment_conversation_id, name, deployment_id)

    def export(self, external_session_id: str = None):
        """
        Export a Deployment Conversation.

        Args:
            external_session_id (str): The external session id associated with the deployment conversation. One of deployment_conversation_id or external_session_id must be provided.

        Returns:
            DeploymentConversationExport: The deployment conversation html export.
        """
        return self.client.export_deployment_conversation(self.deployment_conversation_id, external_session_id)

    def download_artifacts(self):
        """
        Download all artifacts (files/code) for a Deep Agent conversation as a single archive.

        When the conversation's filesystem is archived, returns a .tar; when available, returns a .zip.
        Use with the conversation ID of a Deep Agent conversation to download all generated files locally.


        Args:
            deployment_conversation_id (str): Unique ID of the Deep Agent conversation whose artifacts to download.
        """
        return self.client.download_deployment_conversation_artifacts(self.deployment_conversation_id)

    def construct_agent_conversation_messages_for_llm(
        self, external_session_id: str = None, include_document_contents: bool = True
    ):
        """
        Returns conversation history in a format for LLM calls.

        Args:
            external_session_id (str): External session ID of the conversation.
            include_document_contents (bool): If true, include contents from uploaded documents in the generated messages.

        Returns:
            AgentConversation: Contains a list of AgentConversationMessage that represents the conversation.
        """
        return self.client.construct_agent_conversation_messages_for_llm(
            self.deployment_conversation_id, external_session_id, include_document_contents
        )
