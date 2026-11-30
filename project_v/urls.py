from django.conf import settings
from django.contrib import admin
from django.urls import include, path, re_path
from django.views.static import serve as static_serve

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("companion.urls")),
]

if not settings.DEBUG:
    urlpatterns.append(
        re_path(
            r"^static/(?P<path>.*)$",
            static_serve,
            {"document_root": str(settings.COMPANION_STATIC_DIR)},
        )
    )
