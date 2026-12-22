from .return_class import AbstractApiClass


class HomeWidget(AbstractApiClass):
    """
    A Home Screen widget the caller made in a ChatLLM chat (reainternal/chat_llm/home_widgets.py)

    Args:
        client (ApiClient): An authenticated API Client instance
        widgetId (str): The widget's id; also the layout's id.
        title (str): The widget's name.
        families (list): The sizes it supports: small, medium, large.
        layout (dict): The layout document, format v1 (reainternal/chat_llm/home_widget_layout.py), returned as saved.
        createdAt (str): When it was made, ISO 8601 UTC.
        updatedAt (str): When it last changed, ISO 8601 UTC.
        live (bool): Whether its data is refreshed (from the user's connected accounts, or from an app they published); false leaves the fields below null (paused false).
        liveMode (str): direct (connector reads, free to the user) or app_feed (read from the user's private web app as the user, free to the user).
        paused (bool): Whether the user paused its refreshes (_setHomeWidgetPaused).
        data (dict): The latest values of the layout's data keys (keys verbatim), or null until the first fill.
        dataVersion (str): A token for the values in data (a hash of them), or null until the first fill. _runHomeWidgetAppAction takes it back as dataVersion and refuses a press made on older values.
        dataUpdatedAt (str): When the values last changed, ISO 8601 UTC, or null.
        dataCheckedAt (str): When the last refresh ran, ISO 8601 UTC, or null until the first one.
        dataStatus (str): ok, pending (no fill yet), error (the last refresh failed; data keeps the last good values), reconnect, or no_access (an app_feed widget whose app no longer lets the user in; refreshes stop until _refreshHomeWidget or an unpause).
        dataError (str): A short sentence for the user when data_status is error, reconnect or no_access, else null.
        reconnectService (str): The connector to reconnect (GOOGLECALENDAR, OUTLOOK, GMAILUSER, SLACK) when data_status is reconnect.
        refreshMinutes (int): How often it refreshes: 30, 60, 120, 240 or 1440 (app_feed also 15).
        maxCreditsPerDay (int): Always null for now (no widget's updates are charged).
        creditsToday (float): Always null for now.
        nextAllowedRefreshAt (str): Until when _refreshHomeWidget will not queue another run, ISO 8601 UTC, or null.
        refreshing (bool): Whether a refresh run is queued or running now; false when not live.
        appName (str): For an app_feed widget, the display name of the app it reads (the web app project's name, or its hostname when the project has none); null otherwise.
        appHostname (str): For an app_feed widget, the hostname of the app it reads; null otherwise.
        appUrl (str): For an app_feed widget, the address a tap on the widget opens: the app's root, https://<hostname> (open it in the in-app web view); null otherwise.
        sourceConversationId (str): The chat the widget was made in, as the id the apps use for conversations (the same string as deploymentConversationId elsewhere); null when there is none. A tap on a widget that has no app_url opens this chat.
    """

    def __init__(
        self,
        client,
        widgetId=None,
        title=None,
        families=None,
        layout=None,
        createdAt=None,
        updatedAt=None,
        live=None,
        liveMode=None,
        paused=None,
        data=None,
        dataVersion=None,
        dataUpdatedAt=None,
        dataCheckedAt=None,
        dataStatus=None,
        dataError=None,
        reconnectService=None,
        refreshMinutes=None,
        maxCreditsPerDay=None,
        creditsToday=None,
        nextAllowedRefreshAt=None,
        refreshing=None,
        appName=None,
        appHostname=None,
        appUrl=None,
        sourceConversationId=None,
    ):
        super().__init__(client, None)
        self.widget_id = widgetId
        self.title = title
        self.families = families
        self.layout = layout
        self.created_at = createdAt
        self.updated_at = updatedAt
        self.live = live
        self.live_mode = liveMode
        self.paused = paused
        self.data = data
        self.data_version = dataVersion
        self.data_updated_at = dataUpdatedAt
        self.data_checked_at = dataCheckedAt
        self.data_status = dataStatus
        self.data_error = dataError
        self.reconnect_service = reconnectService
        self.refresh_minutes = refreshMinutes
        self.max_credits_per_day = maxCreditsPerDay
        self.credits_today = creditsToday
        self.next_allowed_refresh_at = nextAllowedRefreshAt
        self.refreshing = refreshing
        self.app_name = appName
        self.app_hostname = appHostname
        self.app_url = appUrl
        self.source_conversation_id = sourceConversationId
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'widget_id': repr(self.widget_id),
            f'title': repr(self.title),
            f'families': repr(self.families),
            f'layout': repr(self.layout),
            f'created_at': repr(self.created_at),
            f'updated_at': repr(self.updated_at),
            f'live': repr(self.live),
            f'live_mode': repr(self.live_mode),
            f'paused': repr(self.paused),
            f'data': repr(self.data),
            f'data_version': repr(self.data_version),
            f'data_updated_at': repr(self.data_updated_at),
            f'data_checked_at': repr(self.data_checked_at),
            f'data_status': repr(self.data_status),
            f'data_error': repr(self.data_error),
            f'reconnect_service': repr(self.reconnect_service),
            f'refresh_minutes': repr(self.refresh_minutes),
            f'max_credits_per_day': repr(self.max_credits_per_day),
            f'credits_today': repr(self.credits_today),
            f'next_allowed_refresh_at': repr(self.next_allowed_refresh_at),
            f'refreshing': repr(self.refreshing),
            f'app_name': repr(self.app_name),
            f'app_hostname': repr(self.app_hostname),
            f'app_url': repr(self.app_url),
            f'source_conversation_id': repr(self.source_conversation_id),
        }
        class_name = "HomeWidget"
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
            'widget_id': self.widget_id,
            'title': self.title,
            'families': self.families,
            'layout': self.layout,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'live': self.live,
            'live_mode': self.live_mode,
            'paused': self.paused,
            'data': self.data,
            'data_version': self.data_version,
            'data_updated_at': self.data_updated_at,
            'data_checked_at': self.data_checked_at,
            'data_status': self.data_status,
            'data_error': self.data_error,
            'reconnect_service': self.reconnect_service,
            'refresh_minutes': self.refresh_minutes,
            'max_credits_per_day': self.max_credits_per_day,
            'credits_today': self.credits_today,
            'next_allowed_refresh_at': self.next_allowed_refresh_at,
            'refreshing': self.refreshing,
            'app_name': self.app_name,
            'app_hostname': self.app_hostname,
            'app_url': self.app_url,
            'source_conversation_id': self.source_conversation_id,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
