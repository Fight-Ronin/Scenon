extends SceneTree
# Drive frame production explicitly when macOS stops scheduling a covered
# application window. The two scene files and all camera paths are unchanged.
func _initialize():
	capture.call_deferred()

func capture():
	var player=load(ProjectSettings.get_setting("application/run/main_scene")).instantiate()
	root.add_child(player)
	await process_frame
	while is_instance_valid(player):
		RenderingServer.force_draw(false,1./60.)
		await process_frame
