return {
    LrSdkVersion = 10.0,
    LrSdkMinimumVersion = 6.0,
    LrToolkitIdentifier = "photo.tagger.lightroom",
    LrPluginName = "Photo Tagger",
    LrPluginInfoUrl = "https://docs.tagger.photo/usage/lightroom/",
    LrPluginInfoProvider = "PluginInfoProvider.lua",
    LrLibraryMenuItems = {
        {
            title = "Tag Selected Photos...",
            file = "TagPhotos.lua",
            -- Not photosSelected, which leaves the item gray when only videos are selected.
            enabledWhen = "anythingSelected",
        },
    },
}
