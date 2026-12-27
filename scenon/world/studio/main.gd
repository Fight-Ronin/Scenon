extends Control

const Dual = preload("res://dual.gd")
const INK = Color("101317")
const BASE = Color("191d23")
const RAISED = Color("262c34")
const LINE = Color("323942")
const MUTED = Color("a6b0be")
const WHITE = Color("f3f6fb")
const MINT = Color("83ebca")
const FAINT = Color("25433d")
const KEYS = ["geometry", "material", "lighting"]
const ICONS = {
	"logo":"M2 7L12 2L22 7L12 12Z M2 12L12 17L22 12 M2 17L12 22L22 17",
	"undo":"M9 4L3 10L9 16 M3 10H14A6 6 0 0 1 20 16V20",
	"redo":"M15 4L21 10L15 16 M21 10H10A6 6 0 0 0 4 16V20",
	"export":"M4 15V20H20V15 M12 15V3 M6 9L12 3L18 9",
	"play":"M6 4L20 12L6 20Z",
	"pause":"M7 5V19 M17 5V19",
	"lock":"M5 11H19V21H5Z M8 11V7A4 4 0 0 1 16 7V11 M12 15V17",
	"free":"M5 11H19V21H5Z M8 11V7A4 4 0 0 1 16 7 M12 15V17",
	"plus":"M12 5V19 M5 12H19",
	"folder":"M3 5H10L13 8H21V20H3Z",
	"box":"M3 7L12 2L21 7V17L12 22L3 17Z M3 7L12 12L21 7 M12 12V22",
	"light":"M12 1V4 M12 20V23 M1 12H4 M20 12H23 M4 4L6 6 M18 18L20 20 M4 20L6 18 M18 6L20 4 M7 12A5 5 0 1 0 17 12A5 5 0 1 0 7 12",
	"paint":"M3 12A9 9 0 1 0 21 12A9 9 0 1 0 3 12 M6 18L18 6 M10 20L20 10 M14 20L20 14"
}

var rooms: Array
var arts: Array
var state = {"room":0,"art":0,"style":"LowPoly","locked":[],"geometry":100,"material":100,"lighting":100}
var back = []
var forward = []
var draft = false
var current_key = ""
var loaded = ""
var pending = {}
var dirty = false
var deadline = 0
var dragging = false
var exported = ""
var playing = false
var clock = 0.0
var wipe = 0.47

var viewer = Dual.new()
var picker = OptionButton.new()
var file = FileDialog.new()
var search = LineEdit.new()
var objects = VBoxContainer.new()
var timeline = HSlider.new()
var cards = HBoxContainer.new()
var art_menu = OptionButton.new()
var sliders = []
var amounts = []
var styles = []
var modes = []
var past
var future
var save
var reveal
var note
var detail
var count
var play
var timestamp
var clear
var palette
var original
var edited
var icon_cache = {}
var previews = {}
var geometry = {}
var local_mode = false
var selected = []
var brush = {"art":-1, "geometry":100, "material":100}
var scope_buttons = []
var illumination = []
var apply_button
var inherit_button
var select_help
var navigation_help
var mix_label
var focus_button
var replace_mode = false
var library_mode = false
var shelf = []
var shelf_list = VBoxContainer.new()
var library_nodes = []
var favorite_button
var extract_button
var import_button
var blend_file = FileDialog.new()
var blend_info = {}
var batch_button
var single_button
var target_label
var shelf_index = -1
var extracting = false
var art_nodes = []
var replacement_nodes = []
var reference_path = ""
var reference_image
var reference_name
var blend_palette
var blend_summary
var reference_help
var generate_button
var restore_button
var slot_title
var started_at = 0
var room_states = {}
var revision = 0
var draft_button
var draft_folder
var resume_path
var closing = false


func surface(c, r=7, edge=Color.TRANSPARENT):
	var s = StyleBoxFlat.new()
	s.bg_color = c
	s.set_corner_radius_all(r)
	s.set_border_width_all(1 if edge.a else 0)
	s.border_color = edge
	return s


func icon(key, color=WHITE, width=18):
	var token = [key,color,width]
	if not icon_cache.has(token):
		var svg = '<svg width="24" height="24" xmlns="http://www.w3.org/2000/svg"><path fill="none" stroke="#%s" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="%s"/></svg>' % [color.to_html(false), ICONS[key]]
		var img = Image.new()
		img.load_svg_from_string(svg, width/24.0)
		icon_cache[token] = ImageTexture.create_from_image(img)
	return icon_cache[token]


func put(node, x, y, w, h):
	add_child(node)
	node.position = Vector2(x,y)
	node.size = Vector2(w,h)
	return node


func panel(x,y,w,h,c,r=0):
	var p = put(Panel.new(),x,y,w,h)
	p.add_theme_stylebox_override("panel",surface(c,r))
	p.mouse_filter = MOUSE_FILTER_IGNORE
	return p


func label(value,x,y,w,h,sz=15,c=WHITE,alignment=HORIZONTAL_ALIGNMENT_LEFT):
	var l = put(Label.new(),x,y,w,h)
	l.add_theme_font_size_override("font_size",sz)
	l.add_theme_color_override("font_color",c)
	l.text = value
	l.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	l.horizontal_alignment = alignment
	l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	return l


func paint(b, bg, fg, outline=Color.TRANSPARENT):
	b.add_theme_stylebox_override("normal",surface(bg,7,outline))
	b.add_theme_stylebox_override("disabled",surface(bg.darkened(.25)))
	b.add_theme_stylebox_override("hover",surface(bg.lerp(WHITE,.11),7,outline))
	b.add_theme_stylebox_override("pressed",surface(bg.lerp(MINT,.18)))
	b.add_theme_stylebox_override("focus",StyleBoxEmpty.new())
	for k in ["font_color","font_hover_color","font_pressed_color","font_focus_color"]:
		b.add_theme_color_override(k,fg)
	b.add_theme_color_override("font_disabled_color",MUTED.darkened(.38))
	b.add_theme_font_size_override("font_size",15)
	b.mouse_default_cursor_shape = CURSOR_POINTING_HAND
	b.focus_mode = FOCUS_NONE


func button(value,x,y,w,h,callback,key="",bg=RAISED,fg=WHITE):
	var b = put(Button.new(),x,y,w,h)
	paint(b,bg,fg)
	b.text = value
	if key:
		b.icon = icon(key,fg)
		b.add_theme_constant_override("h_separation",8)
		if not value:
			b.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
		else:
			for kind in ["normal","hover","pressed","disabled"]:
				b.get_theme_stylebox(kind).content_margin_left = 24
			b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	b.pressed.connect(callback)
	return b


func track(s,x,y,w):
	put(s,x,y,w,24)
	s.focus_mode = FOCUS_NONE
	s.mouse_default_cursor_shape = CURSOR_POINTING_HAND
	for kind in ["slider","grabber_area","grabber_area_highlight"]:
		var line = surface(LINE if kind=="slider" else MINT,2)
		line.content_margin_top = 2
		line.content_margin_bottom = 2
		s.add_theme_stylebox_override(kind,line)
	s.max_value = 100
	s.step = 1


func _ready():
	var library = JSON.parse_string(FileAccess.get_file_as_string("res://catalog.json"))
	rooms = library.rooms
	arts = library.arts
	shelf = library.shelf
	blend_info = library.blend_info
	draft_folder = library.drafts
	resume_path = library.last
	_load_states(library.states)
	if library.initial:
		state = library.initial
	elif arts.is_empty():
		state.art = -1
		_zero()
	panel(0,0,1440,900,INK)
	panel(0,0,1440,72,BASE)
	panel(0,71,1440,1,LINE)
	var logo = put(TextureRect.new(),25,20,32,32)
	logo.texture = icon("logo",MINT,32)
	label("SCENON",68,15,119,42,23)
	label("Studio",178,17,84,40,20,MUTED)
	panel(268,19,1,34,LINE)
	put(picker,294,16,243,40)
	paint(picker,RAISED,WHITE)
	picker.fit_to_longest_item = false
	picker.clip_text = true
	picker.item_selected.connect(_change_room)
	draft_button = button("Resume last",553,16,178,40,_draft_action,"",FAINT,MINT)
	draft_button.visible = not resume_path.is_empty() and not library.initial
	draft_button.tooltip_text = "Restore the last session's rooms, mix and locks"
	past = button("",819,16,42,40,func(): _history(back,forward),"undo")
	future = button("",867,16,42,40,func(): _history(forward,back),"redo")
	past.tooltip_text = "Undo   Ctrl / Cmd + Z"
	future.tooltip_text = "Redo   Ctrl / Cmd + Shift + Z"
	button("Reset",919,16,86,40,_reset)
	import_button = button("Import .blend",1015,16,124,40,_browse_blend,"",FAINT,MINT)
	import_button.tooltip_text = "Select one movable item, then open one or both of its trusted Blender files"
	add_child(blend_file)
	blend_file.access = FileDialog.ACCESS_FILESYSTEM
	blend_file.file_mode = FileDialog.FILE_MODE_OPEN_FILES
	blend_file.title = "Return edited furniture  /  Choose trusted .blend files, one per style"
	blend_file.filters = PackedStringArray(["*.blend ; Blender assets"])
	blend_file.files_selected.connect(_drop)
	extract_button = button("Export 3D",1146,16,102,40,_extract,"",FAINT,MINT)
	extract_button.tooltip_text = "Select one movable object for separate Blender and GLB files in both styles"
	reveal = button("",1255,16,39,40,func(): OS.shell_open(exported),"folder")
	reveal.tooltip_text = "Show last export"
	reveal.disabled = true
	save = button("Export room",1301,16,115,40,_export,"",MINT,INK)
	save.tooltip_text = "Save both styles, editable assets and a reusable Studio recipe"
	for i in 2:
		styles.append(button(["Low Poly","Voxel"][i],24+i*104,87,100,36,_style.bind(i)))
	for i in 2:
		scope_buttons.append(button(["Whole room","Selection"][i],254+i*112,87,109,36,_scope.bind(i==1)))
	scope_buttons.append(button("Replace",478,87,103,36,_replace_scope))
	scope_buttons.append(button("Library",586,87,81,36,_library_scope))
	focus_button = button("Focus",672,87,66,36,_focus_objects)
	for i in 3:
		modes.append(button(["Original","Compare","Edited"][i],745+i*98,87,94,36,_mode.bind(i)))
	put(viewer,24,138,1011,632)
	viewer.picked.connect(_toggle)
	viewer.set_drag_forwarding(Callable(),_can_place,_place)
	viewer.navigated.connect(_pause)
	viewer.split_changed.connect(_wipe)
	original = label("ORIGINAL",40,155,105,31,13,WHITE,HORIZONTAL_ALIGNMENT_CENTER)
	edited = label("EDITED",929,155,90,31,13,WHITE,HORIZONTAL_ALIGNMENT_CENTER)
	for tag in [original,edited]:
		tag.add_theme_stylebox_override("normal",surface(Color("101317d9"),6))
	play = button("",24,786,43,39,_play,"play")
	timestamp = label("",80,786,120,39,15)
	track(timeline,206,794,829)
	timeline.max_value = 599
	timeline.value_changed.connect(_seek)
	navigation_help = label("Drag to look    /    Scroll to move    /    Click an object to lock it",24,832,990,26,14,MUTED)
	note = label("",24,861,1011,32,15,MINT)
	_inspector()
	get_window().files_dropped.connect(_drop)
	room_states[int(state.room)] = state.duplicate(true)
	_restore()


func _inspector():
	panel(1059,72,381,828,BASE)
	panel(1059,72,1,828,LINE)
	var start = get_child_count()
	label("Art direction",1084,90,181,36,22)
	put(art_menu,1260,91,156,34)
	paint(art_menu,RAISED,MINT)
	art_menu.fit_to_longest_item = false
	art_menu.clip_text = true
	art_menu.item_selected.connect(_select_art)
	put(cards,1084,139,332,83)
	cards.add_theme_constant_override("separation",10)
	palette = put(HBoxContainer.new(),1084,232,332,7)
	palette.add_theme_constant_override("separation",3)
	detail = label("",1084,245,332,26,14,MUTED)
	var drop = button("Drop concept art or browse",1084,281,332,46,file_open,"plus",FAINT,MINT)
	drop.tooltip_text = "PNG, JPEG, WebP or JSON (design, direction, Studio)"
	add_child(file)
	file.access = FileDialog.ACCESS_FILESYSTEM
	file.file_mode = FileDialog.FILE_MODE_OPEN_FILE
	file.title = "Open concept art, direction or scene"
	file.filters = PackedStringArray(["*.png,*.jpg,*.jpeg,*.webp,*.json ; Studio files"])
	file.file_selected.connect(func(path): _drop([path]))
	panel(1084,347,332,1,LINE)
	mix_label = label("Mix",1084,362,160,36,22)
	button("Full strength",1287,363,129,34,_full,"",BASE,MINT)
	for i in 3:
		var y = 409+i*66
		var glyph = put(TextureRect.new(),1084,y+4,18,18)
		glyph.texture = icon(["box","paint","light"][i],MUTED)
		var title = label(KEYS[i].capitalize(),1113,y,184,26,16)
		amounts.append(label("",1335,y,81,26,16,MINT,HORIZONTAL_ALIGNMENT_RIGHT))
		var s = HSlider.new()
		track(s,1084,y+28,332)
		sliders.append(s)
		s.drag_started.connect(_begin_drag)
		s.drag_ended.connect(_end_drag)
		s.value_changed.connect(_amount.bind(i))
		if i == 2:
			illumination = [glyph,title,s,amounts[i]]
	apply_button = button("Apply",1084,548,176,45,_assign.bind(false),"",MINT,INK)
	inherit_button = button("Use room",1270,548,146,45,_assign.bind(true))
	inherit_button.tooltip_text = "Remove local direction from just this selection"
	art_nodes = get_children().slice(start)
	art_nodes.erase(file)
	start = get_child_count()
	label("Replace furniture",1084,90,205,36,21)
	panel(1084,138,332,187,INK,8)
	reference_image = put(TextureRect.new(),1088,142,324,179)
	reference_image.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	reference_image.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	reference_name = label("",1091,214,318,35,15,MUTED,HORIZONTAL_ALIGNMENT_CENTER)
	blend_summary = label("BLENDER   /   STATIC MESH",1104,163,292,25,14,MINT)
	blend_palette = put(HBoxContainer.new(),1104,277,292,19)
	blend_palette.add_theme_constant_override("separation",3)
	button("Drop furniture photo or browse",1084,335,332,43,file_open,"plus",FAINT,MINT)
	slot_title = label("",1084,389,332,31,18)
	label("Keeps pose, bounds and original collision.",1084,428,332,22,14,MUTED)
	reference_help = label("",1084,455,332,24,14,MUTED)
	generate_button = button("Generate replacement",1084,492,332,46,_generate,"",MINT,INK)
	restore_button = button("Restore previous furniture",1084,550,332,41,_restore_furniture)
	replacement_nodes = get_children().slice(start)
	start = get_child_count()
	label("Asset library",1084,90,201,36,22)
	label("Drag onto furniture or select a design.",1084,134,332,30,15,MUTED)
	var browser = put(ScrollContainer.new(),1084,175,332,189)
	browser.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	browser.add_child(shelf_list)
	shelf_list.size_flags_horizontal = SIZE_EXPAND_FILL
	target_label = label("",1084,377,332,32,17)
	single_button = button("Fit to selection",1084,419,332,42,_reuse.bind(false),"",MINT,INK)
	batch_button = button("Replace matching",1084,472,332,42,_reuse.bind(true),"",FAINT,MINT)
	label("Same original model only. Locks are skipped.",1084,521,332,26,14,MUTED)
	library_nodes = get_children().slice(start)
	favorite_button = button("＋ Favorite",1297,90,119,36,_favorite,"",FAINT,MINT)
	favorite_button.tooltip_text = "Save the selected replacement to your local library"
	_shelf()
	panel(1084,614,332,1,LINE)
	count = label("",1084,627,222,37,21)
	clear = button("Unlock all",1300,628,116,34,_unlock,"",RAISED,MINT)
	select_help = label("Keep original shape and material",1084,665,332,25,14,MUTED)
	put(search,1084,700,332,36)
	search.placeholder_text = "Find an object"
	var inset = surface(INK,6,LINE)
	inset.content_margin_left = 10
	search.add_theme_stylebox_override("normal",inset)
	search.add_theme_constant_override("minimum_character_width",1)
	search.clear_button_enabled = true
	search.text_changed.connect(_list)
	var scroll = put(ScrollContainer.new(),1084,745,332,139)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.add_child(objects)
	objects.size_flags_horizontal = SIZE_EXPAND_FILL


func _library_scope():
	_replace_scope()
	library_mode = true
	_controls()


func _shelf():
	_empty(shelf_list)
	shelf_index = clampi(shelf_index,0,shelf.size()-1) if shelf else -1
	if not shelf:
		var hint = Label.new()
		hint.text = "Choose a generated item, then + Favorite."
		hint.add_theme_font_size_override("font_size",14)
		shelf_list.add_child(hint)
		return
	for i in shelf.size():
		var row = Button.new()
		shelf_list.add_child(row)
		row.custom_minimum_size.y = 42
		row.clip_text = true
		row.alignment = HORIZONTAL_ALIGNMENT_LEFT
		row.text = "  "+shelf[i].name+"    /    %d shapes" % int(shelf[i].count)
		row.tooltip_text = row.text
		row.icon = icon("box",MINT)
		row.pressed.connect(_choose.bind(i))
		row.set_drag_forwarding(_drag_asset.bind(i),Callable(),Callable())
	_paint_shelf()


func _paint_shelf():
	for i in shelf.size():
		paint(shelf_list.get_child(i),FAINT if i==shelf_index else RAISED,MINT if i==shelf_index else WHITE)


func _choose(index):
	shelf_index = index
	_paint_shelf()
	_controls()


func _drag_asset(_pos,index):
	if started_at or not library_mode:
		return null
	var badge = Label.new()
	badge.text = "   "+shelf[index].name+"   "
	badge.add_theme_stylebox_override("normal",surface(FAINT))
	shelf_list.get_child(index).set_drag_preview(badge)
	return {"furniture":index}


func _drop_target(pos,uid):
	return viewer._pick(pos) if uid=="" else uid


func _can_place(pos,data,uid=""):
	if not library_mode or started_at or not data is Dictionary or not data.has("furniture"):
		return false
	var target = _drop_target(pos,uid)
	return _movable(target) and target not in state.locked


func _place(pos,data,uid=""):
	if _can_place(pos,data,uid):
		selected = [_drop_target(pos,uid)]
		_list(search.text)
		_choose(data.furniture)
		_reuse(false)


func _favorite():
	if favorite_button.disabled:
		return
	queued.append({"action":"collect","state":state.duplicate(true),"uid":selected[0]})


func _browse_blend():
	if not import_button.disabled:
		blend_file.popup_centered_ratio(.72)


func _import_blend(paths):
	if import_button.disabled or not local_mode:
		_status("Select one unlocked movable item in Replace or Library first.",Color.KHAKI)
		return
	if paths.size()>2 or not Array(paths).all(func(p): return p.get_extension().to_lower()=="blend"):
		_status("Choose one trusted .blend per style.",Color.KHAKI)
		return
	if not replace_mode:
		_replace_scope()
	started_at = Time.get_ticks_msec()
	save.disabled = true
	queued.append({"action":"import_blend","state":state.duplicate(true),"uid":selected[0],"paths":paths})
	_controls()
	_status("Reading Blender geometry and base colors, then checking both styles…",Color.KHAKI)


func _blend(uid):
	return blend_info.get(str(state.get("replacements",{}).get(uid,-1)),{})


func _extract():
	if extract_button.disabled:
		return
	extracting = true
	import_button.disabled = true
	get_tree().auto_accept_quit = false
	extract_button.disabled = true
	extract_button.text = "Exporting…"
	queued.append({"action":"extract","state":state.duplicate(true),"uid":selected[0]})
	_status("Exporting editable parts and materials for both styles…",Color.KHAKI)


func _reuse(batch):
	if not library_mode or single_button.disabled:
		return
	started_at = Time.get_ticks_msec()
	save.disabled = true
	queued.append({"action":"reuse","state":state.duplicate(true),"uid":selected[0],"index":shelf_index,"batch":batch})
	_controls()
	_status("Fitting locally and checking both styles…",Color.KHAKI)


func _replace_scope():
	library_mode = false
	local_mode = true
	replace_mode = true
	if selected.size() != 1 or not _movable(selected[0]):
		selected.clear()
	_restore()


func _movable(uid):
	var i = rooms[state.room].ids.find(uid)
	return i >= 0 and i < rooms[state.room].movable


func _replacement_panel():
	var uid = selected[0] if selected else ""
	var active = state.get("replacements",{}).has(uid)
	var busy = started_at != 0
	slot_title.text = uid if uid else "Choose one movable item"
	select_help.text = "Click in the scene or choose from the list."
	navigation_help.text = "Click to select one item    /    F to focus    /    Use the divider to compare"
	restore_button.disabled = busy or not active
	var imported = _blend(uid)
	favorite_button.disabled = busy or not active or not imported.is_empty()
	restore_button.text = "Remove Blender edits" if imported else "Restore previous furniture"
	var groups = rooms[state.room].prototypes
	var matches = groups.keys().filter(func(k): return k not in state.locked and groups[k]==groups.get(uid))
	target_label.text = ("Target    /    "+uid) if uid else "Select one movable item"
	single_button.disabled = busy or not uid or shelf_index<0
	batch_button.disabled = single_button.disabled or matches.size()<2
	batch_button.text = ("Replace all %d matching" % matches.size()) if uid else "Replace matching"
	batch_button.tooltip_text = ", ".join(matches)
	if library_mode:
		navigation_help.text = "Drag a design onto a mesh or a row    /    F to focus    /    Undo restores the whole batch"
		return
	generate_button.disabled = busy or not uid or not reference_path
	var offline = reference_path.get_extension().to_lower() == "json"
	generate_button.text = "Load saved design" if offline else "Generate with Codex"
	reference_help.text = "Saved parts rebuild locally." if offline else "Generate sends the photo and size to Codex."
	reference_name.text = "" if reference_image.texture else ("Saved geometry ready" if offline else ("Replacement applied" if active else "One clear furniture photo"))
	var show_edit = not imported.is_empty() and not reference_path
	blend_summary.visible = show_edit
	blend_palette.visible = show_edit
	reference_name.position = Vector2(1104,195) if show_edit else Vector2(1091,214)
	reference_name.size = Vector2(294,72) if show_edit else Vector2(318,35)
	reference_name.horizontal_alignment = HORIZONTAL_ALIGNMENT_LEFT if show_edit else HORIZONTAL_ALIGNMENT_CENTER
	if show_edit:
		var lines = []
		var stats = geometry.get(_key(state),{}).get(uid,{})
		blend_summary.text = "TRIANGLES    /    SOURCE  →  GAME" if stats else "BLENDER   /   STATIC MESH"
		for k in imported.styles:
			var title = "Low Poly" if k=="LowPoly" else k
			if stats.has(k):
				lines.append(title+"    /    %d  →  %d" % [int(stats[k].source),int(stats[k].runtime)])
			else:
				lines.append(title+"    /    %d mesh groups" % int(imported.counts[k]))
		reference_name.text = "\n".join(lines)
		_palette(blend_palette,imported.palette)
		reference_help.text = "Drop a .blend here to revise this item."
		generate_button.disabled = busy or extracting
		generate_button.text = "Import revised .blend"
	if busy:
		generate_button.text = "Building both styles…"


func _generate():
	if generate_button.disabled or not replace_mode:
		return
	if not reference_path:
		_browse_blend()
		return
	started_at = Time.get_ticks_msec()
	save.disabled = true
	queued.append({"action":"replace","state":state.duplicate(true),"uid":selected[0],"path":reference_path})
	_controls()
	_status("Generating furniture and checking both playable scenes…",Color.KHAKI)


func _restore_furniture():
	if selected.size()!=1 or not state.get("replacements",{}).has(selected[0]):
		return
	_remember()
	var previous = int(_blend(selected[0]).get("previous",-1))
	if previous>=0:
		state.replacements[selected[0]] = previous
	else:
		state.replacements.erase(selected[0])
	if not state.replacements:
		state.erase("replacements")
	_restore()


func file_open():
	file.title = "Furniture photo or saved parts" if replace_mode else "Open concept art, direction or scene"
	file.popup_centered_ratio(.72)


func _empty(parent):
	for child in parent.get_children():
		parent.remove_child(child)
		child.queue_free()


func _list(filter=""):
	_empty(objects)
	var shown = {}
	var pinned = selected if local_mode else state.locked
	var overrides = state.get("local",{})
	var swaps = state.get("replacements",{})
	for uid in pinned + swaps.keys() + overrides.keys() + rooms[state.room].ids:
		if replace_mode and not _movable(uid):
			continue
		var held = uid in state.locked
		if shown.has(uid) or (not filter.is_empty() and uid.findn(filter) < 0):
			continue
		var row = Button.new()
		objects.add_child(row)
		row.custom_minimum_size.y = 31
		var active = uid in pinned
		paint(row,FAINT if active else BASE,MINT if active else WHITE)
		row.clip_text = true
		row.alignment = HORIZONTAL_ALIGNMENT_LEFT
		row.icon = icon("lock" if held else ("box" if local_mode else "free"),MINT if active else MUTED,16)
		row.text = "   " + uid
		if swaps.has(uid):
			row.text += "    /    Blender" if _blend(uid) else "    /    Replaced"
		elif overrides.has(uid):
			row.text += "    /    " + arts[overrides[uid].art].name
		row.disabled = local_mode and held
		row.tooltip_text = "Unlock in Whole room first" if row.disabled else row.text.strip_edges()
		row.pressed.connect(_toggle.bind(uid))
		row.set_drag_forwarding(Callable(),_can_place.bind(uid),_place.bind(uid))
		shown[uid] = true


func _palette(parent,colors):
	_empty(parent)
	for value in colors:
		var rect = ColorRect.new()
		rect.color = Color(value)
		rect.size_flags_horizontal = SIZE_EXPAND_FILL
		rect.mouse_filter = MOUSE_FILTER_IGNORE
		parent.add_child(rect)


func _references():
	var choice = brush.art if local_mode else state.art
	_empty(cards)
	art_menu.clear()
	for art in arts:
		art_menu.add_item("  "+art.name)
	art_menu.select(choice)
	var indices = range(mini(arts.size(),3))
	if choice >= 3:
		indices[2] = choice
	for index in indices:
		var art = arts[index]
		var b = Button.new()
		cards.add_child(b)
		b.custom_minimum_size = Vector2(104,83)
		paint(b,MINT if index == choice else LINE,WHITE)
		b.pressed.connect(_select_art.bind(index))
		b.tooltip_text = art.name+"   /   "+art.hint
		var preview
		if art.image:
			preview = TextureRect.new()
			preview.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
			preview.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
			preview.texture = ImageTexture.create_from_image(Image.load_from_file(art.image))
		else:
			preview = HBoxContainer.new()
			_palette(preview,art.palette)
		b.add_child(preview)
		preview.position = Vector2(3,3)
		preview.size = Vector2(98,77)
		preview.mouse_filter = MOUSE_FILTER_IGNORE
	if choice >= 0:
		var art = arts[choice]
		_palette(palette,art.palette)
		detail.text = art.form.capitalize()+" forms    /    "+art.name
		detail.tooltip_text = art.hint
	else:
		_empty(palette)
		detail.text = "Choose an image to begin"


func _normalize(row):
	for k in KEYS + ["room","art"]:
		row[k] = int(row[k])
	for uid in row.get("replacements",{}):
		row.replacements[uid] = int(row.replacements[uid])
	for params in row.get("local",{}).values():
		for k in ["art","geometry","material"]:
			params[k] = int(params[k])


func _restore():
	_normalize(state)
	if active_room != state.room:
		selected.clear()
		brush = {"art":maxi(0,state.art) if arts else -1,"geometry":100,"material":100}
		# A single saved treatment is an unambiguous selection to resume.
		var overrides = state.get("local",{})
		var ids = overrides.keys().filter(func(uid): return not uid in state.locked)
		var swaps = state.get("replacements",{}).keys().filter(func(uid): return not uid in state.locked)
		reference_path = ""
		reference_image.texture = null
		if swaps:
			if swaps.size()>1 and shelf:
				library_mode = true
			replace_mode = true
			local_mode = true
			selected = [swaps[0]]
		elif not library_mode and ids and ids.all(func(uid): return overrides[uid] == overrides[ids[0]]):
			local_mode = true
			replace_mode = false
			selected = ids
			brush = overrides[ids[0]].duplicate()
	elif local_mode:
		selected = selected.filter(func(uid): return not uid in state.locked)
	picker.clear()
	for room in rooms:
		picker.add_item("   "+room.name)
	picker.select(state.room)
	_references()
	search.clear()
	_list()
	_changed()


func _controls():
	for node in art_nodes:
		node.visible = not replace_mode
	for node in replacement_nodes:
		node.visible = replace_mode and not library_mode
	for node in library_nodes:
		node.visible = library_mode
	favorite_button.visible = replace_mode
	restore_button.visible = replace_mode
	extract_button.disabled = extracting or started_at!=0 or not local_mode or selected.size()!=1 or not _movable(selected[0])
	import_button.disabled = extract_button.disabled
	var controls = brush if local_mode else state
	for i in 3:
		sliders[i].editable = controls.art >= 0
		var value = controls.get(KEYS[i],state[KEYS[i]])
		sliders[i].set_value_no_signal(value)
		amounts[i].text = str(value)+"%"
	for node in illumination:
		node.visible = not local_mode and not replace_mode
	for i in 4:
		var active = i == (3 if library_mode else (2 if replace_mode else int(local_mode)))
		paint(scope_buttons[i],FAINT if active else BASE,MINT if active else MUTED)
	var overrides = state.get("local",{})
	focus_button.visible = local_mode
	focus_button.disabled = selected.is_empty()
	mix_label.text = "Local mix" if local_mode else "Room mix"
	apply_button.visible = local_mode and not replace_mode
	inherit_button.visible = local_mode and not replace_mode
	apply_button.text = "Apply to %d" % selected.size() if selected else "Pick objects"
	apply_button.disabled = selected.is_empty() or brush.art < 0
	if selected and selected.all(func(uid): return overrides.get(uid) == brush):
		apply_button.text = "Applied to %d" % selected.size()
		apply_button.disabled = true
	inherit_button.disabled = not selected.any(func(uid): return overrides.has(uid))
	if local_mode:
		count.text = "Selected   ·   %d" % selected.size()
		clear.text = "Deselect"
		clear.disabled = selected.is_empty()
		select_help.text = "Select objects. Lighting stays shared."
		navigation_help.text = "Click to select or remove    /    Choose art, then Apply    /    Esc clears selection"
	else:
		count.text = "Object locks   ·   %d" % state.locked.size()
		clear.text = "Unlock all"
		clear.disabled = state.locked.is_empty()
		select_help.text = "Keep original shape and material"
		navigation_help.text = "Drag to look    /    Scroll to move    /    Click an object to lock it"
	if replace_mode:
		_replacement_panel()
	elif local_mode and selected.any(func(uid): return state.get("replacements",{}).has(uid)):
		apply_button.disabled = true
		inherit_button.disabled = true
		select_help.text = "Restore the replacement to edit its art."
	viewer.set_selection(selected if local_mode else [])


func _scope(enabled):
	library_mode = false
	replace_mode = false
	local_mode = enabled
	_restore()


func _focus_objects():
	if not selected.is_empty() and not viewer.focus_selection():
		_status("No clear view from the route. Try a smaller selection.",Color.KHAKI)


func _assign(remove):
	if not local_mode or selected.is_empty() or (brush.art < 0 and not remove):
		return
	var changes = state.get("local",{}).duplicate(true)
	for uid in selected:
		if remove:
			changes.erase(uid)
		else:
			changes[uid] = brush.duplicate()
	if changes == state.get("local",{}):
		return
	_remember()
	if changes:
		state["local"] = changes
	else:
		state.erase("local")
	_restore()


func _snapshot():
	# Entries are immutable copies, so history can share unchanged rooms.
	return {"room":state.room,"states":room_states.duplicate()}


func _remember():
	back.push_back(_snapshot())
	if back.size() > 100:
		back.pop_front()
	forward.clear()


func _history(src,dst):
	if src.is_empty():
		return
	dst.push_back(_snapshot())
	var snapshot = src.pop_back()
	room_states = snapshot.states
	state = room_states[snapshot.room].duplicate(true)
	room_states.erase(snapshot.room)
	_restore()


func _unhandled_key_input(event):
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_Z and event.is_command_or_control_pressed():
			if event.shift_pressed:
				_history(forward,back)
			else:
				_history(back,forward)
		elif event.keycode == KEY_SPACE:
			_play()
		elif event.keycode == KEY_ESCAPE and local_mode:
			_unlock()
		elif event.keycode == KEY_F and local_mode:
			_focus_objects()
		elif event.keycode == KEY_TAB:
			_style(1 if state.style == "LowPoly" else 0)


func _change_room(index):
	if index != state.room:
		_remember()
		if room_states.has(index):
			state = room_states[index].duplicate(true)
		else:
			state.room = index
			state.locked = []
			state.erase("local")
			state.erase("replacements")
		_restore()


func _style(index):
	state.style = ["LowPoly","Voxel"][index]
	_changed()


func _select_art(index):
	if local_mode:
		brush.art = index
		_references()
		_controls()
		_status("Reference ready    /    Select objects and click Apply to change them.")
		return
	_remember()
	state.art = index
	if _plain():
		for k in KEYS:
			state[k] = 100
	_restore()


func _toggle(uid):
	if not uid in rooms[state.room].ids:
		return
	if local_mode:
		if replace_mode and not _movable(uid):
			_status("Choose movable furniture, not the building shell.",Color.KHAKI)
			return
		if uid in state.locked:
			_status("Locked    /    Unlock "+uid+" in Whole room first",Color.KHAKI)
			return
		if uid in selected:
			selected.erase(uid)
		else:
			if replace_mode:
				selected.clear()
			if selected.is_empty() and state.get("local",{}).has(uid):
				brush = state["local"][uid].duplicate()
				_references()
			selected.append(uid)
		_list(search.text)
		_controls()
		return
	if state.art < 0:
		return
	_remember()
	if state.locked.has(uid):
		state.locked.erase(uid)
	else:
		state.locked.push_front(uid)
	_list(search.text)
	_changed()


func _unlock():
	if local_mode:
		selected.clear()
		_list(search.text)
		_controls()
		return
	_remember()
	state.locked = []
	_list(search.text)
	_changed()


func _zero():
	state.erase("local")
	state.erase("replacements")
	for k in KEYS:
		state[k] = 0
	state.locked = []


func _reset():
	_remember()
	_zero()
	_restore()


func _full():
	if local_mode:
		brush.geometry = 100
		brush.material = 100
		_controls()
		return
	if state.art >= 0:
		_remember()
		for k in KEYS:
			state[k] = 100
		_restore()


func _plain():
	return state.geometry + state.material + state.lighting == 0


func _begin_drag():
	drag_saved = false
	dragging = true


func _end_drag(_has_changed):
	dragging = false
	deadline = Time.get_ticks_msec()+140


func _amount(value,index):
	if local_mode:
		if index < 2:
			brush[KEYS[index]] = int(value)
			_controls()
		return
	if not dragging or not drag_saved:
		_remember()
	drag_saved = true
	state[KEYS[index]] = int(value)
	_changed()


func _wipe(fraction):
	wipe = fraction
	var active = 0 if wipe == 1 else (2 if wipe == 0 else 1)
	for i in 3:
		paint(modes[i],FAINT if i==active else BASE,MINT if i==active else MUTED)
	original.visible = wipe > .14
	edited.visible = wipe < .86


func _mode(index):
	viewer.set_split([1.0,.47,0.0][index])
	_wipe([1.0,.47,0.0][index])


func _pause():
	playing = false
	play.icon = icon("play")


func _play():
	playing = not playing
	play.icon = icon("pause" if playing else "play")


func _seek(value):
	_pause()
	_frame(value)


func _frame(value):
	clock = value
	timeline.set_value_no_signal(value)
	timestamp.text = "00:%02d   /   00:20" % int(clock / 30)
	viewer.set_frame(clock)


func _status(value, color=MINT):
	note.text = value.replace("\n"," ")
	note.tooltip_text = value
	note.add_theme_color_override("font_color",color)


func _key(s):
	return JSON.stringify([s.room,s.art,s.geometry,s.material,s.lighting,s.locked,s.get("local",{}),s.get("replacements",{})])


func _cached(key):
	var path = previews.get(key,"")
	if path != "" and FileAccess.file_exists(path.path_join("Voxel.scn")):
		return path
	previews.erase(key)
	geometry.erase(key)
	return ""


func _open(folder):
	var base = rooms[state.room].base
	var token = JSON.stringify([base,folder,state.style])
	if loaded != token:
		if not viewer.open_pair(base,folder,state.style):
			_status("Preview unavailable. Check the project files.",Color.SALMON)
			return false
		loaded = token
		if active_room != state.room:
			active_room = state.room
			_seek(0.0)
			if local_mode and selected:
				viewer.set_selection(selected)
				viewer.focus_selection()
	return true


var active_room = -1
var exact_path = ""
var drag_saved = false
var queued = []


func _load_states(entries):
	room_states.clear()
	for row in entries:
		_normalize(row)
		room_states[row.room] = row.duplicate(true)


func _draft_action():
	if revision == 0:
		_drop([resume_path])
	else:
		OS.shell_open(draft_folder)


func _checkpoint():
	revision += 1
	draft_button.visible = true
	draft_button.text = "Saving draft…"
	draft_button.disabled = true
	var snapshot = {"revision":revision,"room":state.room,"states":room_states.values()}
	var f = FileAccess.open("res://snapshot.tmp",FileAccess.WRITE)
	if f:
		f.store_string(JSON.stringify(snapshot))
		f.close()
		if DirAccess.rename_absolute(ProjectSettings.globalize_path("res://snapshot.tmp"), ProjectSettings.globalize_path("res://snapshot.json")) == OK:
			return
	draft_button.text = "Draft failed"
	draft_button.tooltip_text = "Could not save. Export before closing."


func _saved():
	var path = ProjectSettings.globalize_path("res://received.json")
	if DirAccess.rename_absolute(ProjectSettings.globalize_path("res://saved.json"), path) != OK:
		return
	var ack = JSON.parse_string(FileAccess.get_file_as_string(path))
	DirAccess.remove_absolute(path)
	if ack.revision != revision:
		return
	draft_button.text = "Draft failed" if ack.has("error") else "Draft saved"
	draft_button.disabled = ack.has("error")
	draft_button.tooltip_text = ack.get("error","Open local drafts. Drop a draft JSON here to restore it.")


func _preset(index):
	var cached = _cached(JSON.stringify([state.room,index,100,100,100,[],{},{}]))
	return rooms[state.room].presets.get(str(index),cached)


func _changed():
	if room_states.get(state.room) != state or (active_room != state.room and active_room != -1):
		room_states[state.room] = state.duplicate(true)
		_checkpoint()
	past.disabled = back.is_empty()
	future.disabled = forward.is_empty()
	_controls()
	for i in 2:
		var active = state.style == ["LowPoly","Voxel"][i]
		paint(styles[i],FAINT if active else BASE,MINT if active else MUTED)
	_wipe(wipe)
	viewer.set_split(wipe)
	var room = rooms[state.room]
	var preset = _preset(state.art)
	var key = _key(state)
	var full = state.geometry + state.material + state.lighting == 300
	dirty = false
	current_key = ""
	exact_path = _cached(key)
	if exact_path:
		current_key = key
	if not state.has("replacements") and not state.has("local") and (_plain() or (full and preset and state.locked.is_empty())):
		exact_path = room.base if _plain() else preset
		current_key = key
	if current_key == key and draft:
		loaded = ""
		draft = false
	if current_key == key and _open(exact_path):
		_status("Verified    /    %d objects    /    %d movable    /    Low Poly + Voxel" % [room.ids.size(),room.movable])
		return
	if _open(preset if preset else room.base):
		draft = true
		viewer.set_locks(state.locked)
		viewer.set_mix(state.geometry*.01,state.material*.01,state.lighting*.01)
		var groups = {}
		for uid in state.get("local",{}):
			var params = state["local"][uid]
			if uid in state.locked or params.material != 100 or params.geometry != 100:
				continue
			if not groups.has(params.art):
				groups[params.art] = []
			groups[params.art].append(uid)
		for index in groups:
			var source = _preset(index)
			if source:
				viewer.preview_local(source,state.style,groups[index])
		viewer.set_selection(selected if local_mode else [])
		_status("Draft preview    /    Building and checking both styles…",Color.KHAKI)
	dirty = true
	deadline = Time.get_ticks_msec()+280


func _send(req):
	var f = FileAccess.open("res://request.tmp",FileAccess.WRITE)
	f.store_string(JSON.stringify(req))
	f.close()
	DirAccess.rename_absolute(ProjectSettings.globalize_path("res://request.tmp"), ProjectSettings.globalize_path("res://request.json"))
	pending = req


func _export():
	get_tree().auto_accept_quit = false
	save.disabled = true
	save.text = "Exporting…"
	queued.append({"action":"export","state":state.duplicate(true)})
	_status("Exporting both styles to a new project…")


func _notification(what):
	if what == NOTIFICATION_WM_CLOSE_REQUEST and not get_tree().auto_accept_quit:
		closing = true
		_status("Finishing export before closing…")


func _drop(paths):
	if paths.is_empty():
		return
	if Array(paths).any(func(p): return p.get_extension().to_lower()=="blend"):
		_import_blend(paths)
		return
	if replace_mode:
		if started_at:
			_status("A replacement is still building.",Color.KHAKI)
			return
		var path = paths[0]
		var data = JSON.parse_string(FileAccess.get_file_as_string(path)) if path.get_extension().to_lower()=="json" else null
		if not data is Dictionary or data.has("parts"):
			if library_mode:
				_replace_scope()
			reference_path = ""
			reference_image.texture = null
			_replacement_panel()
			queued.append({"action":"reference","path":path,"room":state.room})
			_status("Reading replacement reference…")
			return
	save.disabled = true
	for path in paths:
		queued.append({"action":"load","path":path,"local_mode":local_mode,"room":state.room})
	_status("Reading local file…")


func _reply():
	var result = JSON.parse_string(FileAccess.get_file_as_string("res://answer.json"))
	DirAccess.remove_absolute(ProjectSettings.globalize_path("res://answer.json"))
	var req = pending
	pending = {}
	if req.action == "extract":
		extracting = false
		get_tree().auto_accept_quit = not queued.any(func(r): return r.action=="export")
		extract_button.text = "Export 3D"
		_controls()
	if req.action in ["replace","reuse","import_blend"]:
		started_at = 0
		_controls()
	if req.action in ["load","export","replace","reuse","import_blend"]:
		save.disabled = queued.any(func(r): return r.action in ["load","export","replace","reuse","import_blend"])
	if req.action == "export":
		get_tree().auto_accept_quit = not extracting
		save.text = "Export room"
	var stale = req.has("state") and _key(req.state) != _key(state)
	if result.has("error"):
		closing = false
		if not stale or req.action == "export":
			_status("Could not "+("import Blender file" if req.action=="import_blend" else req.action)+"    /    "+result.error,Color.SALMON)
		return
	if req.action == "collect":
		shelf = result.shelf
		shelf_index = int(result.index)
		_shelf()
		if replace_mode and not stale:
			library_mode = true
			_controls()
		_status("Saved to your local asset library    /    "+shelf[shelf_index].name)
		return
	if req.action == "extract":
		exported = result.exported
		reveal.disabled = false
		reveal.tooltip_text = "Show "+exported
		_status(("Blender + GLB" if result.native else "GLB")+"    /    Both styles saved. Click the folder to open    /    "+exported)
		if closing and get_tree().auto_accept_quit:
			get_tree().quit()
		return
	if req.action == "reference":
		if replace_mode and req.room == state.room:
			reference_path = req.path
			reference_image.texture = ImageTexture.create_from_image(Image.load_from_file(result.image)) if result.image else null
			reference_image.tooltip_text = result.name
			_replacement_panel()
			_status("Reference ready    /    "+result.name)
		return
	if req.action in ["replace","reuse","import_blend"]:
		if stale or not replace_mode or selected != [req.uid]:
			_status("Selection or design changed. Ignored the previous replacement.",Color.KHAKI)
			return
		_remember()
		result.state.style = state.style
		if req.action == "import_blend":
			blend_info = result.blend_info
			reference_path = ""
			reference_image.texture = null
			if result.imported.size()==1:
				result.state.style = result.imported[0]
		state = result.state
		_normalize(state)
		previews[_key(state)] = result.preview
		geometry[_key(state)] = result.get("geometry",{})
		_restore()
		if req.action == "import_blend":
			_status("Verified    /    "+req.uid+"    /    Blender edits applied to "+" + ".join(result.imported))
		if req.action == "reuse":
			_status("Verified both styles    /    %d fitted locally    /    No model calls" % result.applied.size())
		return
	if req.action == "load":
		rooms = result.rooms
		blend_info = result.blend_info
		arts = result.arts
		if result.has("state"):
			_remember()
			if result.has("states"):
				_load_states(result.states)
				room_states.erase(int(result.state.room))
			state = result.state
			_restore()
		elif result.has("art"):
			if req.local_mode == local_mode and req.room == state.room:
				_select_art(int(result.art))
			else:
				_references()
				_status("Reference added to the menu. Scope changed, nothing applied.")
		else:
			_change_room(int(result.room))
		return
	for key in previews.keys():
		_cached(key)
	previews[_key(req.state)] = result.preview
	geometry[_key(req.state)] = result.get("geometry",{})
	if not stale:
		# Always replace a transient mix with the verified scene.
		loaded = ""
		_changed()
	if result.has("exported"):
		exported = result.exported
		reveal.disabled = false
		reveal.tooltip_text = "Show "+exported
		_status("Saved both styles    /    "+exported)
		if closing and get_tree().auto_accept_quit:
			get_tree().quit()


func _process(delta):
	if started_at and replace_mode and not library_mode:
		generate_button.text = "Building both styles…   %ds" % int((Time.get_ticks_msec()-started_at)/1000)
	if FileAccess.file_exists("res://saved.json"):
		_saved()
	if playing:
		_frame(fmod(clock+delta*30,600.0))
	if not pending.is_empty():
		if FileAccess.file_exists("res://answer.json"):
			_reply()
	elif not queued.is_empty():
		_send(queued.pop_front())
	elif dirty and not dragging and Time.get_ticks_msec() >= deadline:
		dirty = false
		_send({"action":"preview","state":state.duplicate(true)})
