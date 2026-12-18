
package com.signconnect.controller;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.Map;

@RestController
@RequestMapping("/api")
public class HealthController {

    @GetMapping("/health")
    public Map<String, Object> healthCheck() {

        return Map.of(
            "status", "UP",
            "application", "SignConnect AI",
            "message", "Backend is running successfully"
        );
    }

    @GetMapping("/welcome")
    public Map<String, String> welcome() {

        return Map.of(
            "project", "SignConnect AI",
            "description", "AI-powered Indian Sign Language communication system",
            "backend", "Java Spring Boot",
            "aiArchitecture", "CNN + BiGRU"
        );
    }
}
