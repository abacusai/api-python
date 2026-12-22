from .return_class import AbstractApiClass


class VoiceAgentListItem(AbstractApiClass):
    """
    An Abacus AI Voice agent in the agents list: the external application, with how the Voice screens draw it.

    Args:
        client (ApiClient): An authenticated API Client instance
        name (str): The name of the external application.
        externalApplicationId (str): The unique identifier of the external application.
        deploymentId (str): The deployment id associated with the external application.
        description (str): The description of the external application.
        logo (str): The logo.
        theme (dict): The theme used for the External Application.
        userGroupIds (list): A list of App User Groups with access to this external application
        useCase (str): Use Case of the project of this deployment
        isAgent (bool): Whether the external application is an agent.
        createdAt (str): When the external application was created.
        status (str): The status of the deployment.
        deploymentConversationRetentionHours (int): The retention policy for the external application.
        managedUserService (str): The external service that is managing the user accounts.
        predictionOverrides (dict): The prediction overrides for the external application.
        isSystemCreated (bool): Whether the external application is system created.
        isVirtualModel (bool): Whether the entry is a virtual model listed under a base router application rather than an external application of its own.
        isCustomizable (bool): Whether the external application is customizable.
        browserAgentTiers (list): The browser extension agent tiers the organization can serve, each with its tier, label, the model it resolves to and the screen frame that model grounds on. Only set when the listing is requested with browser_agent_tiers.
        browserAgentUnavailableMessage (str): Why no browser extension agent tier is available, when browser_agent_tiers is empty.
        browserAgentActionSafetyAvailable (bool): Whether the browser extension's Auto mode (a safety check on each page action) has a model the organization's policy permits. Only set when the listing is requested with browser_agent_tiers.
        isDeprecated (bool): Whether the external application is deprecated.
        isVisible (bool): Whether the external application should be shown in the dropdown.
        hasThinkingOption (bool): Always false; kept for native builds that still read it. Effort is the only reasoning control.
        hasFastMode (bool): Whether the external application has fast mode.
        hasEffortOption (bool): Whether the external application has an effort option.
        availableEffortLevels (list): List of available effort levels for the model (e.g. ['low', 'high']).
        onlyImageGenEnabled (bool): Whether to LLM only allows image generation.
        projectId (str): The project id associated with the external application.
        isCodellmChatmodeSupported (bool): Whether the external application is codellm chatmode supported
        urlPath (str): A short URL-friendly path for the external application. Only set for system created bots.
        deepagentEffortModes (list): List of available effort modes for the Deep Agent. Only applicable for super agent applications.
        defaultDeepagentEffortMode (str): The default effort mode for the Deep Agent. Only applicable for super agent applications.
        deepagentDefaultFromGroup (bool): Whether default_deepagent_effort_mode comes from an admin-set user group default, which seeds new conversations ahead of the user's remembered effort pick. Only applicable for super agent applications.
        channelHandle (str): The @handle that reaches this application from a personal agent's messaging channel.
        voiceIcon (dict): How the Voice screens draw the agent ({tone}); null draws the default.
        voiceWebSites (list): The websites the agent answers visitors on; null when it is on none.
    """

    def __init__(
        self,
        client,
        name=None,
        externalApplicationId=None,
        deploymentId=None,
        description=None,
        logo=None,
        theme=None,
        userGroupIds=None,
        useCase=None,
        isAgent=None,
        createdAt=None,
        status=None,
        deploymentConversationRetentionHours=None,
        managedUserService=None,
        predictionOverrides=None,
        isSystemCreated=None,
        isVirtualModel=None,
        isCustomizable=None,
        browserAgentTiers=None,
        browserAgentUnavailableMessage=None,
        browserAgentActionSafetyAvailable=None,
        isDeprecated=None,
        isVisible=None,
        hasThinkingOption=None,
        hasFastMode=None,
        hasEffortOption=None,
        availableEffortLevels=None,
        onlyImageGenEnabled=None,
        projectId=None,
        isCodellmChatmodeSupported=None,
        urlPath=None,
        deepagentEffortModes=None,
        defaultDeepagentEffortMode=None,
        deepagentDefaultFromGroup=None,
        channelHandle=None,
        voiceIcon=None,
        voiceWebSites=None,
    ):
        super().__init__(client, None)
        self.name = name
        self.external_application_id = externalApplicationId
        self.deployment_id = deploymentId
        self.description = description
        self.logo = logo
        self.theme = theme
        self.user_group_ids = userGroupIds
        self.use_case = useCase
        self.is_agent = isAgent
        self.created_at = createdAt
        self.status = status
        self.deployment_conversation_retention_hours = deploymentConversationRetentionHours
        self.managed_user_service = managedUserService
        self.prediction_overrides = predictionOverrides
        self.is_system_created = isSystemCreated
        self.is_virtual_model = isVirtualModel
        self.is_customizable = isCustomizable
        self.browser_agent_tiers = browserAgentTiers
        self.browser_agent_unavailable_message = browserAgentUnavailableMessage
        self.browser_agent_action_safety_available = browserAgentActionSafetyAvailable
        self.is_deprecated = isDeprecated
        self.is_visible = isVisible
        self.has_thinking_option = hasThinkingOption
        self.has_fast_mode = hasFastMode
        self.has_effort_option = hasEffortOption
        self.available_effort_levels = availableEffortLevels
        self.only_image_gen_enabled = onlyImageGenEnabled
        self.project_id = projectId
        self.is_codellm_chatmode_supported = isCodellmChatmodeSupported
        self.url_path = urlPath
        self.deepagent_effort_modes = deepagentEffortModes
        self.default_deepagent_effort_mode = defaultDeepagentEffortMode
        self.deepagent_default_from_group = deepagentDefaultFromGroup
        self.channel_handle = channelHandle
        self.voice_icon = voiceIcon
        self.voice_web_sites = voiceWebSites
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'name': repr(self.name),
            f'external_application_id': repr(self.external_application_id),
            f'deployment_id': repr(self.deployment_id),
            f'description': repr(self.description),
            f'logo': repr(self.logo),
            f'theme': repr(self.theme),
            f'user_group_ids': repr(self.user_group_ids),
            f'use_case': repr(self.use_case),
            f'is_agent': repr(self.is_agent),
            f'created_at': repr(self.created_at),
            f'status': repr(self.status),
            f'deployment_conversation_retention_hours': repr(self.deployment_conversation_retention_hours),
            f'managed_user_service': repr(self.managed_user_service),
            f'prediction_overrides': repr(self.prediction_overrides),
            f'is_system_created': repr(self.is_system_created),
            f'is_virtual_model': repr(self.is_virtual_model),
            f'is_customizable': repr(self.is_customizable),
            f'browser_agent_tiers': repr(self.browser_agent_tiers),
            f'browser_agent_unavailable_message': repr(self.browser_agent_unavailable_message),
            f'browser_agent_action_safety_available': repr(self.browser_agent_action_safety_available),
            f'is_deprecated': repr(self.is_deprecated),
            f'is_visible': repr(self.is_visible),
            f'has_thinking_option': repr(self.has_thinking_option),
            f'has_fast_mode': repr(self.has_fast_mode),
            f'has_effort_option': repr(self.has_effort_option),
            f'available_effort_levels': repr(self.available_effort_levels),
            f'only_image_gen_enabled': repr(self.only_image_gen_enabled),
            f'project_id': repr(self.project_id),
            f'is_codellm_chatmode_supported': repr(self.is_codellm_chatmode_supported),
            f'url_path': repr(self.url_path),
            f'deepagent_effort_modes': repr(self.deepagent_effort_modes),
            f'default_deepagent_effort_mode': repr(self.default_deepagent_effort_mode),
            f'deepagent_default_from_group': repr(self.deepagent_default_from_group),
            f'channel_handle': repr(self.channel_handle),
            f'voice_icon': repr(self.voice_icon),
            f'voice_web_sites': repr(self.voice_web_sites),
        }
        class_name = "VoiceAgentListItem"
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
            'name': self.name,
            'external_application_id': self.external_application_id,
            'deployment_id': self.deployment_id,
            'description': self.description,
            'logo': self.logo,
            'theme': self.theme,
            'user_group_ids': self.user_group_ids,
            'use_case': self.use_case,
            'is_agent': self.is_agent,
            'created_at': self.created_at,
            'status': self.status,
            'deployment_conversation_retention_hours': self.deployment_conversation_retention_hours,
            'managed_user_service': self.managed_user_service,
            'prediction_overrides': self.prediction_overrides,
            'is_system_created': self.is_system_created,
            'is_virtual_model': self.is_virtual_model,
            'is_customizable': self.is_customizable,
            'browser_agent_tiers': self.browser_agent_tiers,
            'browser_agent_unavailable_message': self.browser_agent_unavailable_message,
            'browser_agent_action_safety_available': self.browser_agent_action_safety_available,
            'is_deprecated': self.is_deprecated,
            'is_visible': self.is_visible,
            'has_thinking_option': self.has_thinking_option,
            'has_fast_mode': self.has_fast_mode,
            'has_effort_option': self.has_effort_option,
            'available_effort_levels': self.available_effort_levels,
            'only_image_gen_enabled': self.only_image_gen_enabled,
            'project_id': self.project_id,
            'is_codellm_chatmode_supported': self.is_codellm_chatmode_supported,
            'url_path': self.url_path,
            'deepagent_effort_modes': self.deepagent_effort_modes,
            'default_deepagent_effort_mode': self.default_deepagent_effort_mode,
            'deepagent_default_from_group': self.deepagent_default_from_group,
            'channel_handle': self.channel_handle,
            'voice_icon': self.voice_icon,
            'voice_web_sites': self.voice_web_sites,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
