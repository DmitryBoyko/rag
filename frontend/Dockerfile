FROM node:20-alpine AS build
WORKDIR /app

COPY package.json package-lock.json* ./
# BuildKit cache keeps npm download cache between rebuilds.
RUN --mount=type=cache,target=/root/.npm \
    npm install

COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.default.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
