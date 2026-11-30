from .return_class import AbstractApiClass


class CustomChatInstructions(AbstractApiClass):
    """
    Custom Chat Instructions

    Args:
        client (ApiClient): An authenticated API Client instance
        userInformationInstructions (str): The behavior instructions for the chat.
        responseInstructions (str): The response instructions for the chat.
        enableCodeExecution (bool): Whether or not code execution is enabled.
        enableImageGeneration (bool): Whether or not image generation is enabled.
        enableWebSearch (bool): Whether or not web search is enabled.
        enablePlayground (bool): Whether or not playground is enabled.
        enableMemories (bool): Whether or not memories are enabled.
        enableMemoryConsolidation (bool): Whether the org has the memory-consolidation ("dreaming") feature enabled.
        hasLegacyChatllmMemories (bool): Whether the user has content in either legacy memory store (ChatLLM /memories/preferences.txt or the DeepAgent explicit_user_preferences folder), so the memories UI keeps them on the old memories view instead of the AI Brain page.
        hasAiBrain (bool): Whether the user has an AI Brain right now (the Pro brain, or a Basic brain an activation trigger turned on), so the Customize page shows its Memory switch only to users who have one.
        experimentalFeatures (dict): Experimental features.
        inheritsDefault (bool): Nothing is set for this model or its app, so the values shown are the user's default instructions, which chat applies to it.
    """

    def __init__(
        self,
        client,
        userInformationInstructions=None,
        responseInstructions=None,
        enableCodeExecution=None,
        enableImageGeneration=None,
        enableWebSearch=None,
        enablePlayground=None,
        enableMemories=None,
        enableMemoryConsolidation=None,
        hasLegacyChatllmMemories=None,
        hasAiBrain=None,
        experimentalFeatures=None,
        inheritsDefault=None,
    ):
        super().__init__(client, None)
        self.user_information_instructions = userInformationInstructions
        self.response_instructions = responseInstructions
        self.enable_code_execution = enableCodeExecution
        self.enable_image_generation = enableImageGeneration
        self.enable_web_search = enableWebSearch
        self.enable_playground = enablePlayground
        self.enable_memories = enableMemories
        self.enable_memory_consolidation = enableMemoryConsolidation
        self.has_legacy_chatllm_memories = hasLegacyChatllmMemories
        self.has_ai_brain = hasAiBrain
        self.experimental_features = experimentalFeatures
        self.inherits_default = inheritsDefault
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'user_information_instructions': repr(self.user_information_instructions),
            f'response_instructions': repr(self.response_instructions),
            f'enable_code_execution': repr(self.enable_code_execution),
            f'enable_image_generation': repr(self.enable_image_generation),
            f'enable_web_search': repr(self.enable_web_search),
            f'enable_playground': repr(self.enable_playground),
            f'enable_memories': repr(self.enable_memories),
            f'enable_memory_consolidation': repr(self.enable_memory_consolidation),
            f'has_legacy_chatllm_memories': repr(self.has_legacy_chatllm_memories),
            f'has_ai_brain': repr(self.has_ai_brain),
            f'experimental_features': repr(self.experimental_features),
            f'inherits_default': repr(self.inherits_default),
        }
        class_name = "CustomChatInstructions"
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
            'user_information_instructions': self.user_information_instructions,
            'response_instructions': self.response_instructions,
            'enable_code_execution': self.enable_code_execution,
            'enable_image_generation': self.enable_image_generation,
            'enable_web_search': self.enable_web_search,
            'enable_playground': self.enable_playground,
            'enable_memories': self.enable_memories,
            'enable_memory_consolidation': self.enable_memory_consolidation,
            'has_legacy_chatllm_memories': self.has_legacy_chatllm_memories,
            'has_ai_brain': self.has_ai_brain,
            'experimental_features': self.experimental_features,
            'inherits_default': self.inherits_default,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
