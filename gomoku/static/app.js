"use strict";

const SIZE = 15;
const BLACK = 1;
const WHITE = -1;
const LETTERS = "ABCDEFGHIJKLMNO";
const STAR_POINTS = new Set([48, 56, 112, 168, 176]);
const COLUMNS = Array.from(LETTERS);
const MODES = {"human-human": "双人对弈", "human-ai": "人机对弈", "ai-ai": "AI 对弈"};
const CONTROLLERS = {human: "玩家", heuristic: "启发式 AI", random: "随机 AI"};

const byId = (id) => document.getElementById(id);
const settings = byId("game-settings");
const grid = byId("intersections");
const start = byId("new-game");
const autoButton = byId("ai-auto");
const stepButton = byId("ai-step");
const errorBox = byId("error");
const retry = byId("retry-ai");
const winningLine = byId("winning-line");

let game = null;
let working = false;
let creating = false;
let gameGeneration = 0;
let autoPlay = false;
let timer = null;
let focused = Math.floor(SIZE * SIZE / 2);

function notation(action) {
    return `${LETTERS[action % SIZE]}${Math.floor(action / SIZE) + 1}`;
}

function colorName(side) {
    return side === BLACK ? "黑方" : "白方";
}

function turnSeat() {
    return game.to_play === BLACK ? game.black : game.white;
}

function modeOfGame() {
    if (game.black === "human" && game.white === "human") return "human-human";
    if (game.black !== "human" && game.white !== "human") return "ai-ai";
    return "human-ai";
}

function lineLabel(value) {
    const label = document.createElement("span");
    label.textContent = value;
    return label;
}

byId("columns").append(...COLUMNS.map(lineLabel));
byId("rows").append(...COLUMNS.map((_, index) => lineLabel(index + 1)));

const points = Array.from({length: SIZE * SIZE}, (_, action) => {
    const button = document.createElement("button");
    button.className = STAR_POINTS.has(action) ? "point star" : "point";
    button.type = "button";
    button.dataset.action = action;
    button.tabIndex = action === focused ? 0 : -1;
    const stone = document.createElement("span");
    stone.className = "stone";
    stone.setAttribute("aria-hidden", "true");
    stone.hidden = true;
    button.append(stone);
    return {button, stone};
});
grid.append(...points.map(({button}) => button));

function setFocus(action) {
    points[focused].button.tabIndex = -1;
    points[action].button.tabIndex = 0;
    focused = action;
}

grid.addEventListener("focusin", (event) => {
    if (event.target.matches(".point")) setFocus(Number(event.target.dataset.action));
});

grid.addEventListener("keydown", (event) => {
    if (!event.target.matches(".point")) return;
    const row = Math.floor(focused / SIZE);
    const col = focused % SIZE;
    const next = {
        ArrowUp: row > 0 ? focused - SIZE : focused,
        ArrowDown: row < SIZE - 1 ? focused + SIZE : focused,
        ArrowLeft: col > 0 ? focused - 1 : focused,
        ArrowRight: col < SIZE - 1 ? focused + 1 : focused,
        Home: focused - col,
        End: focused + SIZE - 1 - col,
    }[event.key];
    if (next !== undefined) {
        event.preventDefault();
        points[next].button.focus();
    }
});

grid.addEventListener("click", (event) => {
    const point = event.target.closest(".point[aria-disabled='false']");
    if (point) void move(false, Number(point.dataset.action));
});

function readSettings() {
    const form = new FormData(settings);
    const mode = form.get("mode");
    if (mode === "human-human") return {black: "human", white: "human"};
    if (mode === "ai-ai") return {black: byId("black-policy").value, white: byId("white-policy").value};
    const opponent = byId("opponent-policy").value;
    return form.get("human-color") === "black"
        ? {black: "human", white: opponent}
        : {black: opponent, white: "human"};
}

function showModeSettings() {
    const mode = new FormData(settings).get("mode");
    byId("color-setting").hidden = mode !== "human-ai";
    byId("opponent-setting").hidden = mode !== "human-ai";
    byId("policy-settings").hidden = mode !== "ai-ai";
}

function setError(message = "") {
    errorBox.textContent = message;
    errorBox.hidden = !message;
}

async function post(path, body) {
    let response;
    try {
        response = await fetch(path, {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(body),
        });
    } catch {
        throw new Error("无法连接棋局服务，请重试。");
    }
    const data = await response.json();
    if (!response.ok) {
        const error = new Error(data.error || "棋局操作失败，请重试。");
        error.game = data.game;
        throw error;
    }
    return data;
}

function renderBoard() {
    const canMove = Boolean(game && !game.terminated && !working && !creating && turnSeat() === "human");
    grid.dataset.hover = game?.to_play === WHITE ? "white" : "black";
    const winningPoints = new Set(game?.winning_line);
    points.forEach(({button, stone}, action) => {
        const occupant = game?.board[Math.floor(action / SIZE)][action % SIZE] ?? 0;
        stone.hidden = occupant === 0;
        stone.className = `stone ${occupant === BLACK ? "black" : "white"}`;
        button.classList.toggle("last", game?.last_move === action);
        button.classList.toggle("winning", winningPoints.has(action));
        button.setAttribute("aria-label", `${notation(action)}，${occupant ? colorName(occupant) : "空位"}`);
        button.setAttribute("aria-disabled", String(!canMove || occupant !== 0));
    });
    winningLine.hidden = winningPoints.size === 0;
    if (!winningLine.hidden) {
        const first = game.winning_line[0];
        const last = game.winning_line.at(-1);
        const spacing = 89.7 / SIZE;
        const dx = (last % SIZE - first % SIZE) * spacing;
        const dy = (Math.floor(last / SIZE) - Math.floor(first / SIZE)) * spacing;
        winningLine.style.left = `${5.15 + (first % SIZE + 0.5) * spacing}%`;
        winningLine.style.top = `${5.15 + (Math.floor(first / SIZE) + 0.5) * spacing}%`;
        winningLine.style.width = `${Math.hypot(dx, dy)}%`;
        winningLine.style.transform = `translateY(-50%) rotate(${Math.atan2(dy, dx)}rad)`;
    }
}

function renderSeat(side, color) {
    const seat = byId(`seat-${color}`);
    const active = !game.terminated && game.to_play === side;
    seat.classList.toggle("is-active", active);
    seat.querySelector(".active-seat").hidden = !active;
    byId(`${color}-controller`).textContent = CONTROLLERS[game[color]];
}

function renderHistory() {
    const list = byId("history-list");
    const history = game.moves.slice(-6);
    list.hidden = history.length === 0;
    byId("history-empty").hidden = history.length > 0;
    list.replaceChildren(...history.map((action, index) => {
        const ply = game.moves.length - history.length + index + 1;
        const item = document.createElement("li");
        item.setAttribute("aria-label", `第 ${ply} 手，${ply % 2 ? "黑方" : "白方"} ${notation(action)}`);
        const marker = document.createElement("span");
        marker.className = `mini-stone ${ply % 2 ? "black" : "white"}`;
        marker.setAttribute("aria-hidden", "true");
        item.append(marker, `${ply} ${notation(action)}`);
        return item;
    }));
}

function render() {
    start.disabled = creating;
    renderBoard();
    if (!game) return;
    const mode = modeOfGame();
    byId("match-mode").textContent = MODES[mode];
    renderSeat(BLACK, "black");
    renderSeat(WHITE, "white");

    const aiMatch = mode === "ai-ai";
    byId("ai-controls").hidden = !aiMatch;
    stepButton.disabled = working || creating || game.terminated || autoPlay;
    autoButton.disabled = creating || game.terminated;
    autoButton.setAttribute("aria-pressed", String(autoPlay));
    byId("auto-text").textContent = autoPlay ? "暂停" : "自动对弈";
    autoButton.querySelector(".play-icon").classList.toggle("is-paused", autoPlay);
    retry.hidden = game.terminated || aiMatch || turnSeat() === "human" || errorBox.hidden;
    retry.disabled = working || creating;

    const status = game.terminated
        ? game.winner ? `${colorName(game.winner)}获胜` : "和棋"
        : `${colorName(game.to_play)}落子`;
    byId("status-text").textContent = status;
    const statusSide = game.terminated ? game.winner : game.to_play;
    byId("status-mark").className = `status-mark ${statusSide === BLACK ? "black" : statusSide === WHITE ? "white" : "finished"}`;
    byId("move-count").textContent = `${game.ply} 手`;
    byId("latest").textContent = game.last_move === null ? "尚未落子" : `最新落子 ${notation(game.last_move)}`;
    const recordStatus = byId("record-status");
    recordStatus.dataset.recorded = String(game.recorded);
    recordStatus.lastElementChild.textContent = game.recorded ? "棋谱自动保存" : "自博弈采样见训练接口";
    renderHistory();
}

function scheduleAI() {
    window.clearTimeout(timer);
    if (!game || game.terminated || working || creating || turnSeat() === "human" || !errorBox.hidden) return;
    const aiMatch = modeOfGame() === "ai-ai";
    if (!aiMatch || autoPlay) timer = window.setTimeout(() => void move(true), aiMatch ? 420 : 230);
}

async function move(ai, action) {
    if (!game || working || creating || game.terminated || (turnSeat() !== "human") !== ai) return;
    const generation = gameGeneration;
    window.clearTimeout(timer);
    working = true;
    setError();
    render();
    try {
        const operation = ai ? "ai" : "move";
        const updated = await post(`/api/games/${game.id}/${operation}`, {ply: game.ply, action});
        if (generation !== gameGeneration) return;
        game = updated;
        if (game.terminated) autoPlay = false;
    } catch (error) {
        if (generation !== gameGeneration) return;
        if (error.game) game = error.game;
        autoPlay = false;
        setError(error.message);
    } finally {
        if (generation === gameGeneration) {
            working = false;
            render();
            scheduleAI();
        }
    }
}

async function newGame() {
    if (creating) return;
    window.clearTimeout(timer);
    autoPlay = false;
    creating = true;
    setError();
    render();
    try {
        game = await post("/api/games", readSettings());
        gameGeneration += 1;
        working = false;
        setError();
        setFocus(Math.floor(SIZE * SIZE / 2));
    } catch (error) {
        setError(error.message);
    } finally {
        creating = false;
        render();
        scheduleAI();
    }
}

settings.addEventListener("change", showModeSettings);
settings.addEventListener("submit", (event) => {
    event.preventDefault();
    void newGame();
});
stepButton.addEventListener("click", () => void move(true));
retry.addEventListener("click", () => void move(true));
autoButton.addEventListener("click", () => {
    autoPlay = !autoPlay;
    setError();
    render();
    scheduleAI();
});
byId("open-guide").addEventListener("click", () => byId("guide").showModal());

showModeSettings();
void newGame();
