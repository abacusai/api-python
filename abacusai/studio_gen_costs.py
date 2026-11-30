from .return_class import AbstractApiClass


class StudioGenCosts(AbstractApiClass):
    """
    Credit cost estimation data for all Studio models.

    Args:
        client (ApiClient): An authenticated API Client instance
        videoCosts (dict): Cost lookup tables for video generation models
        imageCosts (dict): Cost lookup tables for image generation models
        lipSyncCosts (dict): Cost lookup tables for lip sync models
        voiceDesignCredits (int): Flat credit estimate for designing one avatar voice (generateAvatarVoice)
        overhead (int): Fixed credit overhead per generation (agentic loop cost)
        videoOverhead (int): Credit overhead for video/lip-sync generations, used in place of overhead
        adOverhead (int): Credit overhead for a Studio ad, used in place of overhead (research + prompt writing)
        imageDisplayThreshold (int): FE hides image estimates below this many credits (pre-overhead)
        autoVideoEstimateHidden (bool): The org has studio_driver_video_routing on, where an Auto video's model is picked from the message after send: the composer shows no estimate for it
    """

    def __init__(
        self,
        client,
        videoCosts=None,
        imageCosts=None,
        lipSyncCosts=None,
        voiceDesignCredits=None,
        overhead=None,
        videoOverhead=None,
        adOverhead=None,
        imageDisplayThreshold=None,
        autoVideoEstimateHidden=None,
    ):
        super().__init__(client, None)
        self.video_costs = videoCosts
        self.image_costs = imageCosts
        self.lip_sync_costs = lipSyncCosts
        self.voice_design_credits = voiceDesignCredits
        self.overhead = overhead
        self.video_overhead = videoOverhead
        self.ad_overhead = adOverhead
        self.image_display_threshold = imageDisplayThreshold
        self.auto_video_estimate_hidden = autoVideoEstimateHidden
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'video_costs': repr(self.video_costs),
            f'image_costs': repr(self.image_costs),
            f'lip_sync_costs': repr(self.lip_sync_costs),
            f'voice_design_credits': repr(self.voice_design_credits),
            f'overhead': repr(self.overhead),
            f'video_overhead': repr(self.video_overhead),
            f'ad_overhead': repr(self.ad_overhead),
            f'image_display_threshold': repr(self.image_display_threshold),
            f'auto_video_estimate_hidden': repr(self.auto_video_estimate_hidden),
        }
        class_name = "StudioGenCosts"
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
            'video_costs': self.video_costs,
            'image_costs': self.image_costs,
            'lip_sync_costs': self.lip_sync_costs,
            'voice_design_credits': self.voice_design_credits,
            'overhead': self.overhead,
            'video_overhead': self.video_overhead,
            'ad_overhead': self.ad_overhead,
            'image_display_threshold': self.image_display_threshold,
            'auto_video_estimate_hidden': self.auto_video_estimate_hidden,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
