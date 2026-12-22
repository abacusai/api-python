from .return_class import AbstractApiClass


class Bot(AbstractApiClass):
    """
    A persistent chat bot (long-running agent the user messages like a contact)

    Args:
        client (ApiClient): An authenticated API Client instance
        botId (str): The id of the bot.
        ownerUserId (str): The user id of the agent's owner.
        isOwner (bool): Whether the caller owns the agent; False for a teammate's agent shared with the caller (via its conversation).
        canEdit (bool): Whether the caller may edit, delete and re-share the agent (the owner, a teammate shared with the editor role, or any teammate with conversation access to the agent's project).
        ownerEmail (str): The owner's email; shared agents in _listBots only.
        shareScope (str): Who the agent is shared with as an AI TeamMate: ONLY_ME, PEOPLE (specific people / groups) or ORG (everyone at the organization).
        shareRole (str): The caller's role on the agent: OWNER, EDIT (Can edit) or VIEW (Can chat).
        sharedBy (str): The owner's name (else email) when the caller is not the owner.
        memberCount (int): How many people and groups the agent is shared with (the organization itself not counted).
        opened (bool): Whether the caller has a chat with the agent: always for the owner; for a team member once _openBotChat made their private one (deployment_conversation_id is then that chat's, else None).
        name (str): The name of the bot.
        description (str): The description of the bot.
        instructions (str): The user-provided instructions/persona for the bot.
        personality (str): The bot's self-maintained personality (tone, voice, quirks).
        memory (str): The bot's persistent memory notes.
        avatar (str): The avatar for the bot.
        status (str): The current activity status of the bot (IDLE, WORKING, WAITING_FOR_USER).
        lifecycle (str): The lifecycle of the bot (ACTIVE, ARCHIVED).
        role (str): ASSISTANT (default) or COORDINATOR (runs an AGENT_COORDINATOR project).
        deploymentConversationId (str): The bot's persistent conversation id.
        chatllmProjectId (str): The project the agent belongs to (its files, skills and instructions apply, and every teammate who can see the project sees it and every project editor may edit it); None for a personal agent outside a project.
        externalApplicationId (str): The external application id associated with the bot.
        lastMessagePreview (str): A preview of the last message in the bot's conversation.
        lastMessageAt (int): Unix timestamp of the last message in the bot's conversation.
        unreadCount (int): The number of unread bot messages.
        createdAt (int): Unix timestamp of when the bot was created.
        schedule (dict): The bot's heartbeat schedule (frequency/time/day_of_week/timezone), if any.
        template (str): The starter card the agent was created from, so a client can tell whether the user already has that agent; None for an agent built from scratch.
        tasks (list): The bot's named scheduled tasks (daemon_task_id/name/prompt/schedule; event tasks also carry webhook_url); _describeBot only.
        numTasks (int): How many named scheduled tasks the bot has.
        taskPreviews (list): The first two named scheduled tasks still scheduled, for an agent card: name, lifecycle, and schedule_info (the task's live schedule, _listBots) or schedule (the bot's stored copy, elsewhere). The rest are counted by num_tasks.
        numScheduledTasks (int): How many of them are still scheduled (a finished one-off left out, _listBots), for the agent card's count beside task_previews.
        channels (dict): The bot's configured messaging channels keyed by channel name; secret values are masked.
        channelNames (list): Names of the messaging channels configured on the bot (telegram, whatsapp, ...).
        learnedPersonality (str): Personality the bot learned on its own from user feedback; _describeBot only.
        learnedInstructions (str): Rules the bot learned on its own from user feedback; _describeBot only.
        profileHistory (list): Changelog of the bot's self-edits to the learned fields (t/field/old/new, chronological; undo entries flagged); _describeBot only.
        selfReview (dict): Latest self-review state (n/last_t/score/note); _describeBot only.
        playbooks (list): Reusable procedures the bot saved (name/body/t/uses/wins/losses, chronological); _describeBot only.
        proactiveBudget (int): User-set daily cap on proactive messages from high-frequency fires (hourly heartbeat + minute tasks); None when uncapped; _describeBot only.
        chattyGreetings (bool): Whether the agent says a short personal hello when the owner opens its chat in the web UI (default True); _describeBot only.
        voiceReplies (str): When the agent answers in voice on WhatsApp, Telegram, Discord and iMessage: auto (only to a voice note), always or off; _describeBot only.
        quietHours (dict): {'start': 'HH:MM', 'end': 'HH:MM'} window (agent timezone) in which high-frequency fires stay silent; None when the owner turned quiet hours off; _describeBot only.
        agentNetwork (dict): Agent-to-agent messaging state (discoverable/own_agents/contacts); _describeBot only.
        pushNotificationsEnabled (bool): Whether the agent may send mobile push notifications (the agent conversation's own switch); _describeBot only.
        taskEffort (str): The effort (low/normal/high) of the Abacus AI Agent tasks the agent starts, set by its owner; normal leaves it to the agent; _describeBot only.
        timezone (str): The agent's timezone (IANA), which its routines, quiet hours and working hours follow; _describeBot only.
        workHours (dict): The owner's working day {'start': 'HH:MM', 'end': 'HH:MM', 'days': [0-6, 0 = Sunday]} in the agent's timezone; None when not set; _describeBot only.
        channelHandle (str): The @handle that reaches this agent from another agent's messaging channel; None when not set; _describeBot only.
    """

    def __init__(
        self,
        client,
        botId=None,
        ownerUserId=None,
        isOwner=None,
        canEdit=None,
        ownerEmail=None,
        shareScope=None,
        shareRole=None,
        sharedBy=None,
        memberCount=None,
        opened=None,
        name=None,
        description=None,
        instructions=None,
        personality=None,
        memory=None,
        avatar=None,
        status=None,
        lifecycle=None,
        role=None,
        deploymentConversationId=None,
        chatllmProjectId=None,
        externalApplicationId=None,
        lastMessagePreview=None,
        lastMessageAt=None,
        unreadCount=None,
        createdAt=None,
        schedule=None,
        template=None,
        tasks=None,
        numTasks=None,
        taskPreviews=None,
        numScheduledTasks=None,
        channels=None,
        channelNames=None,
        learnedPersonality=None,
        learnedInstructions=None,
        profileHistory=None,
        selfReview=None,
        playbooks=None,
        proactiveBudget=None,
        chattyGreetings=None,
        voiceReplies=None,
        quietHours=None,
        agentNetwork=None,
        pushNotificationsEnabled=None,
        taskEffort=None,
        timezone=None,
        workHours=None,
        channelHandle=None,
    ):
        super().__init__(client, botId)
        self.bot_id = botId
        self.owner_user_id = ownerUserId
        self.is_owner = isOwner
        self.can_edit = canEdit
        self.owner_email = ownerEmail
        self.share_scope = shareScope
        self.share_role = shareRole
        self.shared_by = sharedBy
        self.member_count = memberCount
        self.opened = opened
        self.name = name
        self.description = description
        self.instructions = instructions
        self.personality = personality
        self.memory = memory
        self.avatar = avatar
        self.status = status
        self.lifecycle = lifecycle
        self.role = role
        self.deployment_conversation_id = deploymentConversationId
        self.chatllm_project_id = chatllmProjectId
        self.external_application_id = externalApplicationId
        self.last_message_preview = lastMessagePreview
        self.last_message_at = lastMessageAt
        self.unread_count = unreadCount
        self.created_at = createdAt
        self.schedule = schedule
        self.template = template
        self.tasks = tasks
        self.num_tasks = numTasks
        self.task_previews = taskPreviews
        self.num_scheduled_tasks = numScheduledTasks
        self.channels = channels
        self.channel_names = channelNames
        self.learned_personality = learnedPersonality
        self.learned_instructions = learnedInstructions
        self.profile_history = profileHistory
        self.self_review = selfReview
        self.playbooks = playbooks
        self.proactive_budget = proactiveBudget
        self.chatty_greetings = chattyGreetings
        self.voice_replies = voiceReplies
        self.quiet_hours = quietHours
        self.agent_network = agentNetwork
        self.push_notifications_enabled = pushNotificationsEnabled
        self.task_effort = taskEffort
        self.timezone = timezone
        self.work_hours = workHours
        self.channel_handle = channelHandle
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'bot_id': repr(self.bot_id),
            f'owner_user_id': repr(self.owner_user_id),
            f'is_owner': repr(self.is_owner),
            f'can_edit': repr(self.can_edit),
            f'owner_email': repr(self.owner_email),
            f'share_scope': repr(self.share_scope),
            f'share_role': repr(self.share_role),
            f'shared_by': repr(self.shared_by),
            f'member_count': repr(self.member_count),
            f'opened': repr(self.opened),
            f'name': repr(self.name),
            f'description': repr(self.description),
            f'instructions': repr(self.instructions),
            f'personality': repr(self.personality),
            f'memory': repr(self.memory),
            f'avatar': repr(self.avatar),
            f'status': repr(self.status),
            f'lifecycle': repr(self.lifecycle),
            f'role': repr(self.role),
            f'deployment_conversation_id': repr(self.deployment_conversation_id),
            f'chatllm_project_id': repr(self.chatllm_project_id),
            f'external_application_id': repr(self.external_application_id),
            f'last_message_preview': repr(self.last_message_preview),
            f'last_message_at': repr(self.last_message_at),
            f'unread_count': repr(self.unread_count),
            f'created_at': repr(self.created_at),
            f'schedule': repr(self.schedule),
            f'template': repr(self.template),
            f'tasks': repr(self.tasks),
            f'num_tasks': repr(self.num_tasks),
            f'task_previews': repr(self.task_previews),
            f'num_scheduled_tasks': repr(self.num_scheduled_tasks),
            f'channels': repr(self.channels),
            f'channel_names': repr(self.channel_names),
            f'learned_personality': repr(self.learned_personality),
            f'learned_instructions': repr(self.learned_instructions),
            f'profile_history': repr(self.profile_history),
            f'self_review': repr(self.self_review),
            f'playbooks': repr(self.playbooks),
            f'proactive_budget': repr(self.proactive_budget),
            f'chatty_greetings': repr(self.chatty_greetings),
            f'voice_replies': repr(self.voice_replies),
            f'quiet_hours': repr(self.quiet_hours),
            f'agent_network': repr(self.agent_network),
            f'push_notifications_enabled': repr(self.push_notifications_enabled),
            f'task_effort': repr(self.task_effort),
            f'timezone': repr(self.timezone),
            f'work_hours': repr(self.work_hours),
            f'channel_handle': repr(self.channel_handle),
        }
        class_name = "Bot"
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
            'bot_id': self.bot_id,
            'owner_user_id': self.owner_user_id,
            'is_owner': self.is_owner,
            'can_edit': self.can_edit,
            'owner_email': self.owner_email,
            'share_scope': self.share_scope,
            'share_role': self.share_role,
            'shared_by': self.shared_by,
            'member_count': self.member_count,
            'opened': self.opened,
            'name': self.name,
            'description': self.description,
            'instructions': self.instructions,
            'personality': self.personality,
            'memory': self.memory,
            'avatar': self.avatar,
            'status': self.status,
            'lifecycle': self.lifecycle,
            'role': self.role,
            'deployment_conversation_id': self.deployment_conversation_id,
            'chatllm_project_id': self.chatllm_project_id,
            'external_application_id': self.external_application_id,
            'last_message_preview': self.last_message_preview,
            'last_message_at': self.last_message_at,
            'unread_count': self.unread_count,
            'created_at': self.created_at,
            'schedule': self.schedule,
            'template': self.template,
            'tasks': self.tasks,
            'num_tasks': self.num_tasks,
            'task_previews': self.task_previews,
            'num_scheduled_tasks': self.num_scheduled_tasks,
            'channels': self.channels,
            'channel_names': self.channel_names,
            'learned_personality': self.learned_personality,
            'learned_instructions': self.learned_instructions,
            'profile_history': self.profile_history,
            'self_review': self.self_review,
            'playbooks': self.playbooks,
            'proactive_budget': self.proactive_budget,
            'chatty_greetings': self.chatty_greetings,
            'voice_replies': self.voice_replies,
            'quiet_hours': self.quiet_hours,
            'agent_network': self.agent_network,
            'push_notifications_enabled': self.push_notifications_enabled,
            'task_effort': self.task_effort,
            'timezone': self.timezone,
            'work_hours': self.work_hours,
            'channel_handle': self.channel_handle,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
