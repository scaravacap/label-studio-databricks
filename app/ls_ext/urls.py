from core.urls import urlpatterns as label_studio_urlpatterns
from django.urls import path

from ls_ext import demos, volumes

urlpatterns = [
    path('demos', demos.page, name='demos'),
    path('demos/<slug:slug>', demos.page, name='demo-page'),
    path('demos/<slug:slug>/importar', demos.import_batch, name='demo-import'),
    path('demos/<slug:slug>/modelo', demos.select_model, name='demo-model'),
    path('demos/<slug:slug>/exportar', demos.export, name='demo-export'),
    path('demos/referencias/<int:annotation_id>', demos.use_reference, name='demo-reference'),
    path('demos/sam/<int:task_id>', demos.sam, name='demo-sam'),
    path('volumes', volumes.page, name='ls-ext-volumes'),
    path('volumes/api/list', volumes.api_list_volumes, name='ls-ext-volumes-list'),
    path('volumes/api/import', volumes.api_import, name='ls-ext-volumes-import'),
    path('vol/<path:path>', volumes.serve_file, name='ls-ext-vol'),
] + label_studio_urlpatterns
