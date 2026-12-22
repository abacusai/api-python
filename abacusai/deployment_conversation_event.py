from .return_class import AbstractApiClass


class DeploymentConversationEvent(AbstractApiClass):
    """
    A single deployment conversation message.

    Args:
        client (ApiClient): An authenticated API Client instance
        role (str): The role of the message sender
        text (str): The text of the message
        timestamp (str): The timestamp at which the message was sent
        isDaemonResumeReply (bool): Daemon task conversations only. Whether this user message is a reply to a run's request_user_input (rendered as a normal chat message instead of a task run block).
        isTriggered (bool): Whether this user message was sent by the server rather than typed by the user; with no trigger_source, the scheduler's prompt resuming a paused conversation (e.g. a wait-for-condition check).
        triggerSource (dict): For a server-started user message, what started it (collaborator comments picked up by the agent, a personal agent's delegated brief with `type` bot_delegation and the brief as `task`, or for a turn a feature such as autofix or self-healing started, `type` naming it).
        agentTaskId (str): Personal agent conversations only. On a bot message posting a delegated run's result, the run's task id (the run card it belongs to).
        followUpOffer (str): Personal agent conversations only. On a bot message posting a delegated run's result, the next-step offer that turn closed on, which the chat shows under the result with a Yes button.
        isNoopReply (bool): Personal agent conversations only. Whether this bot message is a server-fired turn's "nothing to report" reply, which clients hide.
        attachmentOnlyMessage (bool): Whether this user message was sent as attachments with no typed text; `text` is then the server-built list of the attachment filenames, which the chat shows as attachment chips only.
        backgroundWake (dict): Cloud CLI conversations only. Set on a user message the client sent to resume the agent for finished background tasks: `tasks` with each task's id, label, exit code, runtime and kind, so a transcript renders the message as task notices rather than as the person speaking.
        userShellCommands (dict): Cloud CLI conversations only. Set on a user message that carries commands the user ran in their own terminal (`!`): `turn` (true when the command ending started the turn and the text is `! <command>`) and `commands`, oldest first, each with `command`, `output`, `exit_code`, `duration_secs`, `interrupted`, `shell_restarted`, `truncated` and, when the client saved a long output, `output_file` (`path`, `lines`, `bytes`, `cut`), so a transcript renders them as command items rather than as the person speaking.
        taskMessageReceipt (dict): Cloud CLI only. The task and message IDs for a turn addressed directly to a subagent.
        midTurn (bool): Set on a user message the agent took into a turn that was still running (a message queued while it worked, or a background wake). The bot messages around it are one turn: only the last one carries the turn's whole spend.
        queuedMessageIds (list): With `mid_turn`: the client-side ids of the queued messages this message delivered, so a client that was away when the turn ended knows which of its queued messages went.
        messageIndex (int): The index of the message in the conversation
        regenerateAttempt (int): The sequence number of regeneration. Not regenerated if 0.
        modelVersion (str): The model instance id associated with the message.
        searchResults (dict): The search results for the message.
        isUseful (bool): Whether this message was marked as useful or not
        feedback (str): The feedback provided for the message
        feedbackType (str): The type of feedback provided for the message
        docInfos (list): A list of information on the documents associated with the message
        keywordArguments (dict): User message only. A dictionary of keyword arguments used to generate response.
        inputParams (dict): User message only. A dictionary of input parameters used to generate response.
        attachments (list): A list of attachments associated with the message.
        responseVersion (str): The version of the response, used to differentiate w/ legacy agent response.
        agentWorkflowNodeId (str): The workflow node id associated with the agent response.
        nextAgentWorkflowNodeId (str): The id of the workflow node to be executed next.
        chatType (str): The type of chat llm that was run for the message.
        agentResponse (dict): Response from the agent. Only for conversation with agents.
        error (str): The error message in case of an error.
        segments (list): The segments of the message.
        streamedData (str): Aggregated streamed messages from the agent.
        streamedSectionData (str): Aggregated streamed section outputs from the agent in a list.
        highlights (dict): Chunks with bounding boxes for highlighting the result sources.
        llmDisplayName (str): The display name of the LLM model used to generate the response. Only used for system-created bots.
        deepagentMode (str): The Deep Agent run mode (e.g. normal or high) associated with the message.
        llmBotIcon (str): The icon location of the LLM model used to generate the response. Only used for system-created bots.
        formResponse (dict): Contains form data response from the user when a Form Segment is given out by the bot.
        routedLlm (str): The LLM that was chosen by RouteLLM to generate the response.
        creditFallback (bool): Whether this response was served on RouteLLM because the organization ran out of credits for the requested model.
        introChips (list): Starter chips clients show under the welcome intro to a new subscriber's first message, in the user's language: dicts with `id`, `label` (the chip) and `message` (what a tap sends).
        computePointsUsed (int): The number of compute points used for the message.
        computerFiles (list): The list of files that were created by the computer agent.
        toolUseRequest (dict): The tool use request for the message.
        toolUseResult (dict | list): The tool use response for the message — a single dict for one tool call, a list for a batched (parallel tool calls) round.
        verificationSummary (str): The summary of the verification process for the message.
        attachedUserFileNames (list): The list of files attached by the user on the message.
        parallelToolResponses (list): The list of processed tool responses for parallel tool execution.
        oldFileContent (str): The content of the file associated with an edit tool request before the file was edited
        allVersions (list): All versions of the last bot message for version switching functionality.
        selectedVersionIndex (int): The index of the currently selected version of the last bot message.
        totalVersions (int): The total number of versions available for the last bot message.
        isLastMessage (bool): Whether this message is the last message in the conversation.
        allowTaskAutomation (bool): Whether to show the automate task button. Only set for the last message in the conversation.
        mediaStudioContext (dict): The Media Studio context for the message, including mode, selected model, preferences, and uploaded files.
        sceneImages (list): Role Play scene illustrations generated for this message (the inline gallery; oldest first).
        savedMemoryBuckets (list): AI Brain memories this turn's consolidation saved ({key, name, op, preview} per bucket).
        recalledMemoryBuckets (list): Bucket keys of AI Brain memories the agent read while producing this response.
        memoryFeedback (dict): The user's feedback on this turn's saved/applied memories, keyed '{action}:{bucket_key}'.
        turnRuntimeSecs (int): DeepAgent turns only. Seconds this response took, from the start of the turn or from the message queued before it.
        turnTotalRuntimeSecs (int): DeepAgent turns only. On the last response of a turn split by messages queued mid-run, seconds the whole turn took.
        turnStopped (bool): DeepAgent turns only. Whether the user stopped the turn before it finished.
        mentions (list): Project agent chats only. Display names of the teammates this user message @mentions.
        teamMessage (bool): Project agent chats only. Whether this user message was posted for teammates with no agent turn.
        threadRootSeq (int): Shared agent chats with threads only. The main-chat message this message was posted under in a thread; absent for main-chat messages.
    """

    def __init__(
        self,
        client,
        role=None,
        text=None,
        timestamp=None,
        isDaemonResumeReply=None,
        isTriggered=None,
        triggerSource=None,
        agentTaskId=None,
        followUpOffer=None,
        isNoopReply=None,
        attachmentOnlyMessage=None,
        backgroundWake=None,
        userShellCommands=None,
        taskMessageReceipt=None,
        midTurn=None,
        queuedMessageIds=None,
        messageIndex=None,
        regenerateAttempt=None,
        modelVersion=None,
        searchResults=None,
        isUseful=None,
        feedback=None,
        feedbackType=None,
        docInfos=None,
        keywordArguments=None,
        inputParams=None,
        attachments=None,
        responseVersion=None,
        agentWorkflowNodeId=None,
        nextAgentWorkflowNodeId=None,
        chatType=None,
        agentResponse=None,
        error=None,
        segments=None,
        streamedData=None,
        streamedSectionData=None,
        highlights=None,
        llmDisplayName=None,
        deepagentMode=None,
        llmBotIcon=None,
        formResponse=None,
        routedLlm=None,
        creditFallback=None,
        introChips=None,
        computePointsUsed=None,
        computerFiles=None,
        toolUseRequest=None,
        toolUseResult=None,
        verificationSummary=None,
        attachedUserFileNames=None,
        parallelToolResponses=None,
        oldFileContent=None,
        allVersions=None,
        selectedVersionIndex=None,
        totalVersions=None,
        isLastMessage=None,
        allowTaskAutomation=None,
        mediaStudioContext=None,
        sceneImages=None,
        savedMemoryBuckets=None,
        recalledMemoryBuckets=None,
        memoryFeedback=None,
        turnRuntimeSecs=None,
        turnTotalRuntimeSecs=None,
        turnStopped=None,
        mentions=None,
        teamMessage=None,
        threadRootSeq=None,
    ):
        super().__init__(client, None)
        self.role = role
        self.text = text
        self.timestamp = timestamp
        self.is_daemon_resume_reply = isDaemonResumeReply
        self.is_triggered = isTriggered
        self.trigger_source = triggerSource
        self.agent_task_id = agentTaskId
        self.follow_up_offer = followUpOffer
        self.is_noop_reply = isNoopReply
        self.attachment_only_message = attachmentOnlyMessage
        self.background_wake = backgroundWake
        self.user_shell_commands = userShellCommands
        self.task_message_receipt = taskMessageReceipt
        self.mid_turn = midTurn
        self.queued_message_ids = queuedMessageIds
        self.message_index = messageIndex
        self.regenerate_attempt = regenerateAttempt
        self.model_version = modelVersion
        self.search_results = searchResults
        self.is_useful = isUseful
        self.feedback = feedback
        self.feedback_type = feedbackType
        self.doc_infos = docInfos
        self.keyword_arguments = keywordArguments
        self.input_params = inputParams
        self.attachments = attachments
        self.response_version = responseVersion
        self.agent_workflow_node_id = agentWorkflowNodeId
        self.next_agent_workflow_node_id = nextAgentWorkflowNodeId
        self.chat_type = chatType
        self.agent_response = agentResponse
        self.error = error
        self.segments = segments
        self.streamed_data = streamedData
        self.streamed_section_data = streamedSectionData
        self.highlights = highlights
        self.llm_display_name = llmDisplayName
        self.deepagent_mode = deepagentMode
        self.llm_bot_icon = llmBotIcon
        self.form_response = formResponse
        self.routed_llm = routedLlm
        self.credit_fallback = creditFallback
        self.intro_chips = introChips
        self.compute_points_used = computePointsUsed
        self.computer_files = computerFiles
        self.tool_use_request = toolUseRequest
        self.tool_use_result = toolUseResult
        self.verification_summary = verificationSummary
        self.attached_user_file_names = attachedUserFileNames
        self.parallel_tool_responses = parallelToolResponses
        self.old_file_content = oldFileContent
        self.all_versions = allVersions
        self.selected_version_index = selectedVersionIndex
        self.total_versions = totalVersions
        self.is_last_message = isLastMessage
        self.allow_task_automation = allowTaskAutomation
        self.media_studio_context = mediaStudioContext
        self.scene_images = sceneImages
        self.saved_memory_buckets = savedMemoryBuckets
        self.recalled_memory_buckets = recalledMemoryBuckets
        self.memory_feedback = memoryFeedback
        self.turn_runtime_secs = turnRuntimeSecs
        self.turn_total_runtime_secs = turnTotalRuntimeSecs
        self.turn_stopped = turnStopped
        self.mentions = mentions
        self.team_message = teamMessage
        self.thread_root_seq = threadRootSeq
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'role': repr(self.role),
            f'text': repr(self.text),
            f'timestamp': repr(self.timestamp),
            f'is_daemon_resume_reply': repr(self.is_daemon_resume_reply),
            f'is_triggered': repr(self.is_triggered),
            f'trigger_source': repr(self.trigger_source),
            f'agent_task_id': repr(self.agent_task_id),
            f'follow_up_offer': repr(self.follow_up_offer),
            f'is_noop_reply': repr(self.is_noop_reply),
            f'attachment_only_message': repr(self.attachment_only_message),
            f'background_wake': repr(self.background_wake),
            f'user_shell_commands': repr(self.user_shell_commands),
            f'task_message_receipt': repr(self.task_message_receipt),
            f'mid_turn': repr(self.mid_turn),
            f'queued_message_ids': repr(self.queued_message_ids),
            f'message_index': repr(self.message_index),
            f'regenerate_attempt': repr(self.regenerate_attempt),
            f'model_version': repr(self.model_version),
            f'search_results': repr(self.search_results),
            f'is_useful': repr(self.is_useful),
            f'feedback': repr(self.feedback),
            f'feedback_type': repr(self.feedback_type),
            f'doc_infos': repr(self.doc_infos),
            f'keyword_arguments': repr(self.keyword_arguments),
            f'input_params': repr(self.input_params),
            f'attachments': repr(self.attachments),
            f'response_version': repr(self.response_version),
            f'agent_workflow_node_id': repr(self.agent_workflow_node_id),
            f'next_agent_workflow_node_id': repr(self.next_agent_workflow_node_id),
            f'chat_type': repr(self.chat_type),
            f'agent_response': repr(self.agent_response),
            f'error': repr(self.error),
            f'segments': repr(self.segments),
            f'streamed_data': repr(self.streamed_data),
            f'streamed_section_data': repr(self.streamed_section_data),
            f'highlights': repr(self.highlights),
            f'llm_display_name': repr(self.llm_display_name),
            f'deepagent_mode': repr(self.deepagent_mode),
            f'llm_bot_icon': repr(self.llm_bot_icon),
            f'form_response': repr(self.form_response),
            f'routed_llm': repr(self.routed_llm),
            f'credit_fallback': repr(self.credit_fallback),
            f'intro_chips': repr(self.intro_chips),
            f'compute_points_used': repr(self.compute_points_used),
            f'computer_files': repr(self.computer_files),
            f'tool_use_request': repr(self.tool_use_request),
            f'tool_use_result': repr(self.tool_use_result),
            f'verification_summary': repr(self.verification_summary),
            f'attached_user_file_names': repr(self.attached_user_file_names),
            f'parallel_tool_responses': repr(self.parallel_tool_responses),
            f'old_file_content': repr(self.old_file_content),
            f'all_versions': repr(self.all_versions),
            f'selected_version_index': repr(self.selected_version_index),
            f'total_versions': repr(self.total_versions),
            f'is_last_message': repr(self.is_last_message),
            f'allow_task_automation': repr(self.allow_task_automation),
            f'media_studio_context': repr(self.media_studio_context),
            f'scene_images': repr(self.scene_images),
            f'saved_memory_buckets': repr(self.saved_memory_buckets),
            f'recalled_memory_buckets': repr(self.recalled_memory_buckets),
            f'memory_feedback': repr(self.memory_feedback),
            f'turn_runtime_secs': repr(self.turn_runtime_secs),
            f'turn_total_runtime_secs': repr(self.turn_total_runtime_secs),
            f'turn_stopped': repr(self.turn_stopped),
            f'mentions': repr(self.mentions),
            f'team_message': repr(self.team_message),
            f'thread_root_seq': repr(self.thread_root_seq),
        }
        class_name = "DeploymentConversationEvent"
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
            'role': self.role,
            'text': self.text,
            'timestamp': self.timestamp,
            'is_daemon_resume_reply': self.is_daemon_resume_reply,
            'is_triggered': self.is_triggered,
            'trigger_source': self.trigger_source,
            'agent_task_id': self.agent_task_id,
            'follow_up_offer': self.follow_up_offer,
            'is_noop_reply': self.is_noop_reply,
            'attachment_only_message': self.attachment_only_message,
            'background_wake': self.background_wake,
            'user_shell_commands': self.user_shell_commands,
            'task_message_receipt': self.task_message_receipt,
            'mid_turn': self.mid_turn,
            'queued_message_ids': self.queued_message_ids,
            'message_index': self.message_index,
            'regenerate_attempt': self.regenerate_attempt,
            'model_version': self.model_version,
            'search_results': self.search_results,
            'is_useful': self.is_useful,
            'feedback': self.feedback,
            'feedback_type': self.feedback_type,
            'doc_infos': self.doc_infos,
            'keyword_arguments': self.keyword_arguments,
            'input_params': self.input_params,
            'attachments': self.attachments,
            'response_version': self.response_version,
            'agent_workflow_node_id': self.agent_workflow_node_id,
            'next_agent_workflow_node_id': self.next_agent_workflow_node_id,
            'chat_type': self.chat_type,
            'agent_response': self.agent_response,
            'error': self.error,
            'segments': self.segments,
            'streamed_data': self.streamed_data,
            'streamed_section_data': self.streamed_section_data,
            'highlights': self.highlights,
            'llm_display_name': self.llm_display_name,
            'deepagent_mode': self.deepagent_mode,
            'llm_bot_icon': self.llm_bot_icon,
            'form_response': self.form_response,
            'routed_llm': self.routed_llm,
            'credit_fallback': self.credit_fallback,
            'intro_chips': self.intro_chips,
            'compute_points_used': self.compute_points_used,
            'computer_files': self.computer_files,
            'tool_use_request': self.tool_use_request,
            'tool_use_result': self.tool_use_result,
            'verification_summary': self.verification_summary,
            'attached_user_file_names': self.attached_user_file_names,
            'parallel_tool_responses': self.parallel_tool_responses,
            'old_file_content': self.old_file_content,
            'all_versions': self.all_versions,
            'selected_version_index': self.selected_version_index,
            'total_versions': self.total_versions,
            'is_last_message': self.is_last_message,
            'allow_task_automation': self.allow_task_automation,
            'media_studio_context': self.media_studio_context,
            'scene_images': self.scene_images,
            'saved_memory_buckets': self.saved_memory_buckets,
            'recalled_memory_buckets': self.recalled_memory_buckets,
            'memory_feedback': self.memory_feedback,
            'turn_runtime_secs': self.turn_runtime_secs,
            'turn_total_runtime_secs': self.turn_total_runtime_secs,
            'turn_stopped': self.turn_stopped,
            'mentions': self.mentions,
            'team_message': self.team_message,
            'thread_root_seq': self.thread_root_seq,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
